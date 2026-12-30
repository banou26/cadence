#!/usr/bin/env bash
# Build the optional AVC and HEVC decoder with a WASI SDK and a pinned FFmpeg release.
# A second path gets the module that compares the decoder kernels with FFmpeg's C code, for tests/stream/kernels.test.ts.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
full() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
dest=$(full "${1:?Pass the destination .wasm path}")
kernels=${2:+$(full "$2")}
sdk=${WASI_SDK_PATH:?Set WASI_SDK_PATH to the WASI SDK directory}
export PATH="$sdk/bin:$PATH"
test -x "$sdk/bin/clang"
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
if [[ -n "${FFMPEG_TAR:-}" ]]; then
  cp "$FFMPEG_TAR" "$dir/ffmpeg.tar.xz"
else
  curl -fsSL --max-time 300 --retry 2 https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz -o "$dir/ffmpeg.tar.xz"
fi
cd "$dir"
echo '1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433  ffmpeg.tar.xz' | shasum -a 256 -c -
tar -xJf ffmpeg.tar.xz
cd ffmpeg-9.1
# Engines run memory.copy and memory.fill as calls out of the module, which costs more than the few bytes of most copies here.
flags="-O3 -flto -msimd128 -mno-bulk-memory -mno-bulk-memory-opt -fvisibility=hidden"
./configure --target-os=none --arch=wasm32 --enable-cross-compile \
  --cc=clang --ld=clang --ar=llvm-ar --nm=llvm-nm --ranlib=llvm-ranlib --strip=llvm-strip --host-cc=cc \
  --disable-everything --disable-runtime-cpudetect --disable-programs --disable-doc \
  --disable-avfilter --disable-avdevice --disable-swscale --disable-swresample \
  --disable-network --disable-pthreads --disable-w32threads --disable-os2threads \
  --disable-autodetect --disable-debug --disable-shared --enable-static --enable-decoder=h264,hevc \
  --extra-cflags="$flags -D_WASI_EMULATED_SIGNAL -ffunction-sections -fdata-sections" \
  --extra-ldflags=-lwasi-emulated-signal
# Keep FFmpeg's per-file flags and the original position in the static library.
cp "$here/paired.h" libavcodec/hevc/
mv libavcodec/hevc/hevcdec.c libavcodec/hevc/hevcdec.c.in
awk -f "$here/predict.awk" libavcodec/hevc/hevcdec.c.in > libavcodec/hevc/hevcdec.c
cp "$here/whole.h" libavcodec/
mv libavcodec/h264_mc_template.c libavcodec/h264_mc_template.c.in
awk -f "$here/macroblock.awk" libavcodec/h264_mc_template.c.in > libavcodec/h264_mc_template.c
cp "$here/avc-edges.h" libavcodec/
mv libavcodec/h264_slice.c libavcodec/h264_slice.c.in
awk -f "$here/edges.awk" libavcodec/h264_slice.c.in > libavcodec/h264_slice.c
cp "$here/rows.h" libavcodec/
mv libavcodec/videodsp_template.c libavcodec/videodsp_template.c.in
awk -f "$here/rows.awk" libavcodec/videodsp_template.c.in > libavcodec/videodsp_template.c
make -j"${JOBS:-4}" libavcodec/libavcodec.a libavutil/libavutil.a

compile() { clang $flags -std=gnu17 -DHAVE_AV_CONFIG_H -I. -Wno-pointer-sign -c "$1" -o "$2"; }
# Without -flto, which would also take a C library that needs more from the host than a worker offers. Without wasm-opt,
# which clang runs when it finds one, and which makes this code slower.
link() {
  clang -O3 --no-wasm-opt -mexec-model=reactor "${@:2}" -Llibavcodec -Llibavutil -lavcodec -lavutil \
    -lwasi-emulated-signal -lwasi-emulated-process-clocks -lm \
    -Wl,--lto-O3 -Wl,--gc-sections -Wl,--strip-all -Wl,--max-memory=1073741824 -Wl,-z,stack-size=2097152 -o "$1"
}
for name in packets hevc residual avc avc-bin boundaries; do compile "$here/$name.c" "$name.o"; done
link "$dest" packets.o hevc.o residual.o avc.o avc-bin.o boundaries.o
if [[ -n "$kernels" ]]; then
  compile "$here/../tests/stream/kernels.c" kernels.o
  sed -n '/^static void loop_filter(/,/^}/p' libavcodec/h264_slice.c > filter-row.inc
  compile "$here/../tests/stream/avc-rows.c" avc-rows.o
  link "$kernels" kernels.o avc-rows.o
fi
