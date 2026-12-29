//! Compute kernels on the graphics processor.
use std::cell::RefCell;
use std::collections::HashMap;
use std::pin::pin;
use std::task::{Context, Poll, Waker};
use wgpu::util::DeviceExt;

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    sampler: wgpu::Sampler,
    module: wgpu::ShaderModule,
    kernels: RefCell<HashMap<&'static str, wgpu::ComputePipeline>>,
}

/// Uniform values of all kernels; the order is that of `Params` in the shader.
#[derive(Clone, Copy, Default)]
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
    pub layer: f32,
    pub coarse: [f32; 2],
    pub cell: f32,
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
            self.layer.to_bits(),
            self.coarse[0].to_bits(),
            self.coarse[1].to_bits(),
            self.cell.to_bits(),
            0,
        ]
        .iter()
        .flat_map(|x| x.to_le_bytes())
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
        let (device, queue) = wait(adapter.request_device(&Default::default()))
            .map_err(|e| format!("cannot use the graphics processor {}: {e}", info.name))?;
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::include_wgsl!("blur.wgsl"));
        Ok(Gpu {
            device,
            queue,
            sampler,
            module,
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
                usage: U::STORAGE | U::COPY_SRC,
                mapped_at_creation: false,
            }),
            len,
        }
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
        let g = self.gpu;
        let mut kernels = g.kernels.borrow_mut();
        let kernel = kernels.entry(name).or_insert_with(|| {
            g.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &g.module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
        });
        let params = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &p.bytes(),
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
        if matches!(name, "copy" | "dual") {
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
    pub fn read(mut self, v: &Values) -> Result<Vec<f32>, String> {
        use wgpu::BufferUsages as U;
        let size = v.len as u64 * 4;
        let copy = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: U::MAP_READ | U::COPY_DST,
            mapped_at_creation: false,
        });
        self.encoder
            .copy_buffer_to_buffer(&v.buffer, 0, &copy, 0, size);
        let device = &self.gpu.device;
        self.gpu.queue.submit([self.encoder.finish()]);
        copy.map_async(wgpu::MapMode::Read, .., |_| ());
        let failed = |e: String| format!("the graphics processor failed: {e}");
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| failed(e.to_string()))?;
        let bytes = copy
            .get_mapped_range(..)
            .map_err(|e| failed(e.to_string()))?;
        Ok(bytes
            .as_chunks()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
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
