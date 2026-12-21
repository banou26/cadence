;; Rebuild in web with wasm-as --enable-simd src/source/check.wat -o src/source/check.wasm
;; Two pictures in adjacent slots rounded up to 64 bytes. The host
;; exposes only the packed bytes. Both tails stay zero after allocation.
(module
  (memory (export "memory") 1 4096)
  (func (export "same") (param $stride i32) (result i32)
    (local $pos i32)
    (local $other i32)
    (local $diff v128)
    (loop $next
      (local.set $other (i32.add (local.get $pos) (local.get $stride)))
      (local.set $diff
        (v128.or (local.get $diff)
          (v128.or
            (v128.or
              (v128.xor (v128.load (local.get $pos)) (v128.load (local.get $other)))
              (v128.xor (v128.load offset=16 (local.get $pos)) (v128.load offset=16 (local.get $other))))
            (v128.or
              (v128.xor (v128.load offset=32 (local.get $pos)) (v128.load offset=32 (local.get $other)))
              (v128.xor (v128.load offset=48 (local.get $pos)) (v128.load offset=48 (local.get $other)))))))
      (br_if $next
        (i32.lt_u (local.tee $pos (i32.add (local.get $pos) (i32.const 64))) (local.get $stride))))
    (i32.eqz (v128.any_true (local.get $diff)))))
