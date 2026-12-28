#!/bin/sh
# Print the Homebrew formula: homebrew-formula.sh <owner/repo> <version> <artifacts dir>
set -eu
repo=$1 version=$2 dir=$3

asset() {
  sha=$(awk '{print $1}' "$dir/tebure-$1.sha256")
  [ "${#sha}" -eq 64 ] || { echo "bad checksum for $1" >&2; exit 1; }
  cat <<EOF
      url "https://github.com/$repo/releases/download/v$version/tebure-$1"
      sha256 "$sha"
EOF
}

cat <<EOF
class Tebure < Formula
  desc "Video stabilization without a camera profile, for AI agents"
  homepage "https://github.com/$repo"
  version "$version"
  license any_of: ["MIT", "Apache-2.0"]

  depends_on "ffmpeg"

  on_macos do
    on_arm do
EOF
asset aarch64-darwin
printf '    end\n    on_intel do\n'
asset x86_64-darwin
printf '    end\n  end\n\n  on_linux do\n    on_arm do\n'
asset aarch64-linux
printf '    end\n    on_intel do\n'
asset x86_64-linux
cat <<'EOF'
    end
  end

  def install
    bin.install Dir["tebure-*"].first => "tebure"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/tebure --version")
  end
end
EOF
