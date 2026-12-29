;; Rebuild in web with wasm-as src/link/places.wat -o src/link/places.wasm
;; Compare the ordinary rounding first. The caller rechecks each mismatch
;; in doubles, including the two possible roundings at a near tie.
(module
  (memory (export "memory") 6 6)
  (func $place (param $v f64) (param $last f64) (result f32)
    (local $g f32)
    (local.set $g (f32.demote_f64
      (f64.sub (f64.div (f64.mul (local.get $v) (f64.const 2)) (local.get $last)) (f64.const 1))))
    (f32.min (f32.demote_f64 (local.get $last)) (f32.max (f32.const 0)
      (f32.mul (f32.demote_f64 (local.get $last))
        (f32.div (f32.add (local.get $g) (f32.const 1)) (f32.const 2))))))
  (func (export "different") (param $xx f64) (param $xy f64) (param $tx f64)
      (param $yx f64) (param $yy f64) (param $ty f64) (result i32)
    (local $c i32) (local $n i32) (local $p i32) (local $x f64) (local $y f64)
    (local $u f64) (local $v f64) (local $inside i32)
    (loop $next
      (local.set $x (f64.convert_i32_u (i32.rem_u (local.get $c) (i32.const 240))))
      (local.set $y (f64.convert_i32_u (i32.div_u (local.get $c) (i32.const 240))))
      (local.set $u (f64.add (f64.add (f64.mul (local.get $xx) (local.get $x))
        (f64.mul (local.get $xy) (local.get $y))) (local.get $tx)))
      (local.set $v (f64.add (f64.add (f64.mul (local.get $yx) (local.get $x))
        (f64.mul (local.get $yy) (local.get $y))) (local.get $ty)))
      (local.set $inside (i32.and
        (i32.and (f64.ge (local.get $u) (f64.const 0)) (f64.le (local.get $u) (f64.const 239)))
        (i32.and (f64.ge (local.get $v) (f64.const 0)) (f64.le (local.get $v) (f64.const 134)))))
      (local.set $p (i32.mul (local.get $c) (i32.const 12)))
      (if (i32.or
        (f32.ne (f32.load offset=8 (local.get $p)) (f32.convert_i32_u (local.get $inside)))
        (i32.or
          (f32.ne (f32.load (local.get $p)) (call $place (local.get $u) (f64.const 239)))
          (f32.ne (f32.load offset=4 (local.get $p)) (call $place (local.get $v) (f64.const 134)))))
        (then
          ;; At most one index per triple, always behind the next unread triple.
          (i32.store (i32.mul (local.get $n) (i32.const 4)) (local.get $c))
          (local.set $n (i32.add (local.get $n) (i32.const 1)))))
      (br_if $next (i32.lt_u (local.tee $c (i32.add (local.get $c) (i32.const 1))) (i32.const 32400))))
    (local.get $n)))
