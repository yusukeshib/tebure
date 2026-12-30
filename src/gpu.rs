//! Compute kernels on the graphics processor.
use crate::tone::Tone;
use std::cell::RefCell;
use std::collections::HashMap;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use wgpu::util::DeviceExt;

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    sampler: wgpu::Sampler,
    module: wgpu::ShaderModule,
    warp: wgpu::ShaderModule,
    track: wgpu::ShaderModule,
    colour: wgpu::ShaderModule,
    inner: wgpu::ShaderModule,
    kernels: RefCell<HashMap<&'static str, wgpu::ComputePipeline>>,
}

/// Uniform values of all kernels; the order is that of `Params` in the shader.
#[derive(Clone, Default)]
pub struct Params {
    pub size: [f32; 2],
    pub nodes: [f32; 2],
    pub e: f32,
    pub e2: f32,
    pub gain: f32,
    pub top: f32,
    pub n: i32,
    pub r: i32,
    pub off: u32,
    pub sigma: f32,
    pub coarse: [f32; 2],
    pub cell: f32,
    pub tone: Arc<Tone>,
}

impl Params {
    fn bytes(&self) -> Vec<u8> {
        [
            self.size[0].to_bits(),
            self.size[1].to_bits(),
            self.nodes[0].to_bits(),
            self.nodes[1].to_bits(),
            self.e.to_bits(),
            self.e2.to_bits(),
            self.gain.to_bits(),
            self.top.to_bits(),
            self.n as u32,
            self.r as u32,
            self.off,
            self.sigma.to_bits(),
            self.coarse[0].to_bits(),
            self.coarse[1].to_bits(),
            self.cell.to_bits(),
            0,
        ]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .chain(self.tone.bytes())
        .collect()
    }
}

/// Values on a grid of up to three dimensions.
pub struct Image {
    view: wgpu::TextureView,
}

pub struct Values {
    buffer: wgpu::Buffer,
    /// Number of values.
    len: usize,
}

pub struct Stage(wgpu::Buffer);

impl Stage {
    /// Whether it is for so many values.
    pub fn holds(&self, len: usize) -> bool {
        self.0.size() == len as u64 * 4
    }
}

/// Commands on their way.
pub struct Started(Option<wgpu::SubmissionIndex>);

pub enum Bind<'a> {
    Image(u32, &'a Image),
    Values(u32, &'a Values),
    Sampler,
}

/// Commands that run together.
pub struct Batch<'a> {
    gpu: &'a Gpu,
    encoder: wgpu::CommandEncoder,
}

fn with_tone(code: &str) -> wgpu::ShaderModuleDescriptor<'static> {
    let code = [code, include_str!("tone.wgsl")].concat();
    wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(code.into()),
    }
}

/// Futures of the native backends are ready at once.
fn wait<T>(f: impl Future<Output = T>) -> T {
    let mut f = pin!(f);
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            return v;
        }
        std::thread::yield_now();
    }
}

impl Gpu {
    pub fn new() -> Result<Self, String> {
        let options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        };
        let adapter = wait(wgpu::Instance::default().request_adapter(&options))
            .map_err(|e| format!("no usable graphics processor: {e}"))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!("no usable graphics processor, only {}", info.name));
        }
        // Large frames need more than the guaranteed size of a buffer.
        let most = adapter.limits();
        let wanted = wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_buffer_size: most.max_buffer_size,
                max_storage_buffer_binding_size: most.max_storage_buffer_binding_size,
                ..Default::default()
            },
            ..Default::default()
        };
        let (device, queue) = wait(adapter.request_device(&wanted))
            .map_err(|e| format!("cannot use the graphics processor {}: {e}", info.name))?;
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let module = device.create_shader_module(with_tone(include_str!("blur.wgsl")));
        let warp = device.create_shader_module(wgpu::include_wgsl!("warp.wgsl"));
        let track = device.create_shader_module(wgpu::include_wgsl!("track.wgsl"));
        let colour = device.create_shader_module(with_tone(include_str!("colour.wgsl")));
        let inner = device.create_shader_module(wgpu::include_wgsl!("inner.wgsl"));
        Ok(Gpu {
            device,
            queue,
            sampler,
            module,
            warp,
            track,
            colour,
            inner,
            kernels: RefCell::default(),
        })
    }

    fn texture(&self, [w, h, d]: [usize; 3], parts: usize, target: bool) -> wgpu::Texture {
        use wgpu::TextureUsages as U;
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: w as u32,
                height: h as u32,
                depth_or_array_layers: d.max(1) as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: if d > 0 {
                wgpu::TextureDimension::D3
            } else {
                wgpu::TextureDimension::D2
            },
            format: if parts == 1 {
                wgpu::TextureFormat::R16Float
            } else {
                wgpu::TextureFormat::Rgba16Float
            },
            usage: if target {
                U::TEXTURE_BINDING | U::STORAGE_BINDING
            } else {
                U::TEXTURE_BINDING | U::COPY_DST
            },
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    /// An image for kernels to write.
    pub fn image(&self, w: usize, h: usize) -> Image {
        let t = self.texture([w, h, 0], 4, true);
        Image {
            view: t.create_view(&Default::default()),
        }
    }

    /// `levels` pictures in one image, each half as large as the one before, and
    /// each of them alone.
    pub fn levels(&self, w: usize, h: usize, levels: usize) -> (Image, Vec<Image>) {
        use wgpu::TextureUsages as U;
        let t = self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: w as u32,
                height: h as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: U::TEXTURE_BINDING | U::STORAGE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let one = |k| Image {
            view: t.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: k as u32,
                mip_level_count: Some(1),
                ..Default::default()
            }),
        };
        let all = Image {
            view: t.create_view(&Default::default()),
        };
        (all, (0..levels).map(one).collect())
    }

    /// An image with `parts` (1 or 4) values at every place; a depth of 0 makes
    /// it two-dimensional.
    pub fn upload(&self, size: [usize; 3], parts: usize, v: &[f32]) -> Image {
        let t = self.texture(size, parts, false);
        let mut bytes = vec![0u8; v.len() * 2];
        crate::blur::rows(&mut bytes, size[0] * parts * 2, |y, line| {
            for (x, b) in line.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                b.copy_from_slice(&half(v[y * size[0] * parts + x]).to_le_bytes());
            }
        });
        self.queue.write_texture(
            t.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((size[0] * parts * 2) as u32),
                rows_per_image: Some(size[1] as u32),
            },
            t.size(),
        );
        Image {
            view: t.create_view(&Default::default()),
        }
    }

    pub fn values(&self, len: usize) -> Values {
        use wgpu::BufferUsages as U;
        Values {
            buffer: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: len as u64 * 4,
                usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
                mapped_at_creation: false,
            }),
            len,
        }
    }

    /// Writes bytes to the start of `v`, which has room for them in whole words.
    pub fn fill(&self, v: &Values, bytes: &[u8]) {
        let (words, rest) = bytes.split_at(bytes.len() / 4 * 4);
        self.queue.write_buffer(&v.buffer, 0, words);
        if !rest.is_empty() {
            let mut last = [0; 4];
            last[..rest.len()].copy_from_slice(rest);
            self.queue
                .write_buffer(&v.buffer, words.len() as u64, &last);
        }
    }

    /// Whether frames of so many bytes fit.
    pub fn holds(&self, bytes: usize) -> bool {
        let l = self.device.limits();
        bytes as u64 <= l.max_buffer_size.min(l.max_storage_buffer_binding_size)
    }

    /// Memory to read values of a kernel from.
    pub fn stage(&self, len: usize) -> Stage {
        use wgpu::BufferUsages as U;
        Stage(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: len as u64 * 4,
            usage: U::MAP_READ | U::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    /// Waits for the commands and hands over the bytes of the values.
    pub fn collect<T>(
        &self,
        started: Started,
        stage: &Stage,
        take: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, String> {
        let copy = &stage.0;
        let failed = |e: String| format!("the graphics processor failed: {e}");
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: started.0,
                timeout: None,
            })
            .map_err(|e| failed(e.to_string()))?;
        let bytes = copy
            .get_mapped_range(..)
            .map_err(|e| failed(e.to_string()))?;
        let out = take(&bytes);
        drop(bytes);
        copy.unmap();
        Ok(out)
    }

    pub fn batch(&self) -> Batch<'_> {
        Batch {
            gpu: self,
            encoder: self.device.create_command_encoder(&Default::default()),
        }
    }
}

impl Batch<'_> {
    /// Runs a kernel on `groups` workgroups.
    pub fn run(&mut self, name: &'static str, p: &Params, groups: [usize; 2], binds: &[Bind]) {
        self.dispatch(name, &self.gpu.module, &p.bytes(), groups, binds);
    }

    /// Runs the kernel that resamples a plane.
    pub fn warp(&mut self, params: &[u8], groups: [usize; 2], binds: &[Bind]) {
        self.dispatch("warp", &self.gpu.warp, params, groups, binds);
    }

    /// Runs a kernel that follows points.
    pub fn track(&mut self, name: &'static str, params: &[u8], groups: [usize; 2], binds: &[Bind]) {
        self.dispatch(name, &self.gpu.track, params, groups, binds);
    }

    /// Runs a kernel on `jobs` pairs of blocks.
    pub fn inner(&mut self, name: &'static str, params: &[u8], jobs: usize, binds: &[Bind]) {
        self.dispatch(name, &self.gpu.inner, params, [jobs, 1], binds);
    }

    /// Runs a kernel on stored frames.
    pub fn colour(
        &mut self,
        name: &'static str,
        params: &[u8],
        groups: [usize; 2],
        binds: &[Bind],
    ) {
        self.dispatch(name, &self.gpu.colour, params, groups, binds);
    }

    fn dispatch(
        &mut self,
        name: &'static str,
        module: &wgpu::ShaderModule,
        params: &[u8],
        groups: [usize; 2],
        binds: &[Bind],
    ) {
        let g = self.gpu;
        let mut kernels = g.kernels.borrow_mut();
        let kernel = kernels.entry(name).or_insert_with(|| {
            g.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
        });
        let params = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: params,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: params.as_entire_binding(),
        }];
        entries.extend(binds.iter().map(|b| match b {
            Bind::Image(binding, i) => wgpu::BindGroupEntry {
                binding: *binding,
                resource: wgpu::BindingResource::TextureView(&i.view),
            },
            Bind::Values(binding, v) => wgpu::BindGroupEntry {
                binding: *binding,
                resource: v.buffer.as_entire_binding(),
            },
            Bind::Sampler => wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&g.sampler),
            },
        }));
        // Kernels without parameters do not have the first binding.
        if matches!(
            name,
            "base" | "halve" | "slope" | "first" | "far" | "bend" | "noise"
        ) {
            entries.remove(0);
        }
        let group = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &kernel.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups[0] as u32, groups[1] as u32, 1);
    }

    pub fn submit(self) {
        self.gpu.queue.submit([self.encoder.finish()]);
    }

    /// Runs the commands and returns the values.
    pub fn read(self, v: &Values) -> Result<Vec<f32>, String> {
        let stage = self.gpu.stage(v.len);
        self.fetch(v, &stage, |bytes| {
            let words = bytes.as_chunks().0.iter();
            words.map(|b| f32::from_le_bytes(*b)).collect()
        })
    }

    /// Starts the commands; [`Gpu::collect`] gives the bytes of the values.
    pub fn start(mut self, v: &Values, stage: &Stage) -> Started {
        let copy = &stage.0;
        self.encoder
            .copy_buffer_to_buffer(&v.buffer, 0, copy, 0, v.len as u64 * 4);
        let index = self.gpu.queue.submit([self.encoder.finish()]);
        copy.map_async(wgpu::MapMode::Read, .., |_| ());
        Started(index)
    }

    /// Runs the commands and hands over the bytes of the values.
    pub fn fetch<T>(
        self,
        v: &Values,
        stage: &Stage,
        take: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, String> {
        let gpu = self.gpu;
        let started = self.start(v, stage);
        gpu.collect(started, stage, take)
    }
}

/// Bits of a 16-bit float; tiny values become 0.
fn half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = (b >> 16 & 0x8000) as u16;
    let v = (b & 0x7fff_ffff) + 0x1000;
    if v < 0x3880_0000 {
        sign
    } else if v >= 0x4780_0000 {
        sign | 0x7bff
    } else {
        sign | ((v - 0x3800_0000) >> 13) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        for (x, h) in [
            (0.0, 0),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (0.5, 0x3800),
            (65504.0, 0x7bff),
            (1e9, 0x7bff),
            (0.333_251_95, 0x3555),
        ] {
            assert_eq!(half(x), h, "{x}");
        }
    }
}
