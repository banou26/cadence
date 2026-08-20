{ pkgs ? import <nixpkgs> { } }:
pkgs.mkShell {
  packages = [ pkgs.python313 pkgs.ffmpeg pkgs.git ];
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib pkgs.zlib pkgs.zstd pkgs.libGL pkgs.glib pkgs.libz
  ] + ":/run/opengl-driver/lib";
}
