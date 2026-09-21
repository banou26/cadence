/* Tiny browser-only parity controls. No motion or decomposition certification. */
(function (scope) {
  "use strict";

  const TOLERANCE = Object.freeze({absolute: 0.02, relative: 0.000002});

  function scalarSSD(fixture, ignoreMask = false) {
    const {width, height, tw, th, image, template, mask} = fixture;
    const columns = width - tw + 1;
    const rows = height - th + 1;
    const result = new Float64Array(rows * columns);
    for (let y = 0; y < rows; ++y) {
      for (let x = 0; x < columns; ++x) {
        let value = 0;
        for (let v = 0; v < th; ++v) {
          for (let u = 0; u < tw; ++u) {
            for (let c = 0; c < 3; ++c) {
              const ti = (v * tw + u) * 3 + c;
              const ii = ((y + v) * width + x + u) * 3 + c;
              const delta = (image[ii] - template[ti]) * (ignoreMask ? 1 : mask[ti]);
              value += delta * delta;
            }
          }
        }
        result[y * columns + x] = value;
      }
    }
    return {rows, columns, values: result};
  }

  function patterned(length, seed) {
    let state = seed >>> 0;
    return Float32Array.from({length}, () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return 8 + ((state >>> 8) % 384) / 8;
    });
  }

  function fixture(name, positions, nuisance = false, grain = false) {
    const width = 12, height = 8, tw = 3, th = 3;
    const image = patterned(width * height * 3, 901);
    const template = patterned(tw * th * 3, 711);
    const mask = new Float32Array(tw * th * 3).fill(1);
    for (const pixel of [0, 4]) mask.fill(0, pixel * 3, pixel * 3 + 3);
    for (const [x, y] of positions) {
      for (let v = 0; v < th; ++v) {
        for (let u = 0; u < tw; ++u) {
          for (let c = 0; c < 3; ++c) {
            const ti = (v * tw + u) * 3 + c;
            const ii = ((y + v) * width + x + u) * 3 + c;
            image[ii] = nuisance && mask[ti] === 0 ? 63 - template[ti] : template[ti];
          }
        }
      }
    }
    if (grain) {
      for (let i = 0; i < image.length; ++i) image[i] += ((i * 17 % 9) - 4) / 32;
    }
    return {name, width, height, tw, th, image, template, mask, positions, nuisance, grain};
  }

  function minimumLocations(map, tolerance = 0) {
    const minimum = Math.min(...map.values);
    const locations = [];
    for (let i = 0; i < map.values.length; ++i) {
      if (Math.abs(map.values[i] - minimum) <= tolerance) {
        locations.push([i % map.columns, Math.floor(i / map.columns)]);
      }
    }
    return {minimum, locations};
  }

  async function arrayHash(array) {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), x => x.toString(16).padStart(2, "0")).join("");
  }

  async function checkFixture(cv, input) {
    const oracle = scalarSSD(input);
    const exact = minimumLocations(oracle);
    const expectedLocations = [...input.positions].sort((a, b) => a[1] - b[1] || a[0] - b[0]);
    if (JSON.stringify(exact.locations) !== JSON.stringify(expectedLocations)) {
      throw new Error(`Malformed fixture oracle minima: ${input.name}`);
    }
    const before = {};
    for (const key of ["image", "template", "mask"]) before[key] = await arrayHash(input[key]);
    const mats = [];
    try {
      const source = cv.matFromArray(input.height, input.width, cv.CV_32FC3, input.image);
      mats.push(source);
      const template = cv.matFromArray(input.th, input.tw, cv.CV_32FC3, input.template);
      mats.push(template);
      const mask = cv.matFromArray(input.th, input.tw, cv.CV_32FC3, input.mask);
      mats.push(mask);
      const output = new cv.Mat();
      mats.push(output);
      cv.matchTemplate(source, template, output, cv.TM_SQDIFF, mask);
      if (output.rows !== oracle.rows || output.cols !== oracle.columns || output.type() !== cv.CV_32FC1) {
        throw new Error(`Wrong result shape/type: ${input.name}`);
      }
      const actual = new Float32Array(output.data32F);
      let maximumAbsoluteError = 0, maximumToleranceRatio = 0, mismatchCount = 0;
      for (let i = 0; i < actual.length; ++i) {
        const error = Math.abs(actual[i] - oracle.values[i]);
        const limit = TOLERANCE.absolute + TOLERANCE.relative * Math.abs(oracle.values[i]);
        maximumAbsoluteError = Math.max(maximumAbsoluteError, error);
        maximumToleranceRatio = Math.max(maximumToleranceRatio, error / limit);
        if (!Number.isFinite(actual[i]) || error > limit) ++mismatchCount;
      }
      const chosen = cv.minMaxLoc(output).minLoc;
      const winningLocationCorrect = exact.locations.some(([x, y]) => x === chosen.x && y === chosen.y);
      const actualMinimum = minimumLocations({...oracle, values: actual});
      const numericallyTied = minimumLocations({...oracle, values: actual}, 2 * TOLERANCE.absolute);
      const after = {};
      for (const key of ["image", "template", "mask"]) after[key] = await arrayHash(input[key]);
      const preserved = JSON.stringify(before) === JSON.stringify(after);
      const unmasked = scalarSSD(input, true);
      const selectedIndex = input.positions[0][1] * oracle.columns + input.positions[0][0];
      const maskControl = !input.nuisance || (oracle.values[selectedIndex] === 0 && unmasked.values[selectedIndex] > 0);
      const grainControl = !input.grain || oracle.values[selectedIndex] > 0;
      return {
        name: input.name,
        passed: mismatchCount === 0 && winningLocationCorrect && preserved && maskControl && grainControl,
        image_shape: [input.height, input.width, 3], template_shape: [input.th, input.tw, 3],
        dtype: "float32", channel_order: "BGR", code_range: [0, 255],
        mask_dtype: "float32", mask_values: [0, 1], mask_channels: 3,
        input_sha256: before, input_hashes_unchanged: preserved,
        map_shape: [oracle.rows, oracle.columns], compared_cells: actual.length,
        tolerance: TOLERANCE, maximum_absolute_error: maximumAbsoluteError,
        maximum_tolerance_ratio: maximumToleranceRatio, mismatched_cells: mismatchCount,
        scalar_minimum: exact, cv_minimum: actualMinimum,
        cv_min_max_loc: [chosen.x, chosen.y], winning_location_in_scalar_argmin: winningLocationCorrect,
        cv_locations_within_two_absolute_tolerances: numericallyTied.locations,
        ambiguous_scalar_minimum: exact.locations.length > 1,
        masked_ssd_at_embedded_location: oracle.values[selectedIndex],
        unmasked_ssd_at_embedded_location: unmasked.values[selectedIndex],
        scalar_score_map: Array.from(oracle.values), cv_score_map: Array.from(actual),
        grain_amplitude_codes: input.grain ? 0.125 : 0,
      };
    } finally {
      for (const mat of mats.reverse()) mat.delete();
    }
  }

  scope.runMaskedSSDSmoke = async function runMaskedSSDSmoke(cv) {
    if (!cv || typeof cv.Mat !== "function" || typeof cv.matchTemplate !== "function") {
      throw new Error("Pass an initialized OpenCV runtime, not its Promise/thenable.");
    }
    const cases = [];
    for (const input of [
      fixture("unique_translation", [[4, 2]]),
      fixture("masked_out_nuisance", [[4, 2]], true),
      fixture("equal_minima_ambiguous", [[1, 1], [7, 4]]),
      fixture("small_deterministic_grain", [[4, 2]], false, true),
    ]) cases.push(await checkFixture(cv, input));
    return {
      schema: "browser_masked_ssd_smoke_v1", status: cases.every(item => item.passed) ? "passed" : "failed",
      operation: "cv.matchTemplate(CV_32FC3, CV_32FC3, TM_SQDIFF, CV_32FC3 binary mask)",
      oracle: "Independent scalar JavaScript float64 accumulation over float32 input values",
      scope: "Tiny deterministic browser arithmetic and ambiguity controls only; no real-anime, layer, rendering, realtime, or performance claim",
      opencv_version: typeof cv.getVersionString === "function" ? cv.getVersionString() : null,
      opencv_build_information: cv.getBuildInformation(),
      browser_user_agent: navigator.userAgent, webassembly_available: typeof WebAssembly === "object",
      tolerance_purpose: "Fixed numerical test tolerance, not a visual acceptance or motion-selection threshold",
      cases, case_count: cases.length, compared_cells: cases.reduce((n, item) => n + item.compared_cells, 0),
      native_or_python_matching_used: false,
    };
  };
})(globalThis);
