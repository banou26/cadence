{ pkgs ? import <nixpkgs> { } }:
pkgs.mkShell {
  packages = [ pkgs.uv pkgs.ffmpeg pkgs.git pkgs.watchexec ];
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib pkgs.zlib pkgs.zstd pkgs.libGL pkgs.glib pkgs.libz
  ] + ":/run/opengl-driver/lib";
}
