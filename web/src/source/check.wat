;; Rebuild in web with wasm-as --enable-simd src/source/check.wat -o src/source/check.wasm
;; Two tightly packed 1920 by 1080 I420 pictures, 3110400 bytes each. Each loop
;; compares 64 bytes, including the last byte of the second chroma plane.
(module
  (memory (export "memory") 95 95)
  (func (export "same") (result i32)
    (local $pos i32)
    (local $diff v128)
    (loop $next
      (local.set $diff
        (v128.or (local.get $diff)
          (v128.or
            (v128.or
              (v128.xor (v128.load (local.get $pos)) (v128.load offset=3110400 (local.get $pos)))
              (v128.xor (v128.load offset=16 (local.get $pos)) (v128.load offset=3110416 (local.get $pos))))
            (v128.or
              (v128.xor (v128.load offset=32 (local.get $pos)) (v128.load offset=3110432 (local.get $pos)))
              (v128.xor (v128.load offset=48 (local.get $pos)) (v128.load offset=3110448 (local.get $pos)))))))
      (br_if $next
        (i32.lt_u (local.tee $pos (i32.add (local.get $pos) (i32.const 64))) (i32.const 3110400))))
    (i32.eqz (v128.any_true (local.get $diff)))))
