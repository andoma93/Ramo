use super::*;

fn args(extra: &str) -> Result<Options> {
    let base = "--model sample --allow-model --allow-cpu --allow-gpu --immutable";
    Options::parse(
        format!("{base} {extra}")
            .split_whitespace()
            .map(str::to_owned),
    )
}

#[test]
fn permissions_and_bounds() {
    for skip in [
        "--immutable",
        "--allow-model",
        "--allow-cpu",
        "--allow-gpu",
        "--model",
    ] {
        let base = "--model sample --allow-model --allow-cpu --allow-gpu --immutable";
        assert!(
            Options::parse(
                base.split_whitespace()
                    .filter(|x| *x != skip)
                    .map(str::to_owned)
            )
            .is_err()
        );
    }
    for bad in [
        "--cache-mib 0",
        "--cache-mib 257",
        "--layer 48",
        "--layer -1",
        "--repeat 0",
        "--repeat 17",
        "--allow-model",
        "--other",
    ] {
        assert!(args(bad).is_err());
    }
    let valid = args("--layer 47 --repeat 2 --cache-mib 64 --emit-output").unwrap();
    assert_eq!(
        (valid.layer, valid.repeat, valid.cache_mib, valid.emit),
        (47, 2, 64, true)
    );
}

#[test]
fn checked_input() {
    for bad in [vec![0u8;MAX_INPUT+1],b"{}".to_vec(),b"{\"hidden\":[1]}".to_vec(),
                json!({"hidden":vec![1.0;WIDTH],"layer":5}).to_string().into_bytes(),
                json!({"hidden":vec![1.0;WIDTH],"route":{"ids":[1],"weights":[1.0]}}).to_string().into_bytes(),
                json!({"hidden":vec![1.0;WIDTH],"reference":{"ids":[0,1,2,3,4,5,6,7],"output":vec![0;WIDTH]}}).to_string().into_bytes()] {
        assert!(next_row(&mut bad.as_slice()).is_err());
    }
    let s = json!({"hidden":vec![0.0;WIDTH]}).to_string();
    let mut input = s.as_bytes();
    assert!(next_row(&mut input).unwrap().is_some());
    assert!(next_row(&mut input).unwrap().is_none());
}

#[test]
fn tie_break_and_stability() {
    let mut logits = [1000.0; EXPERTS];
    logits[127] += 1.0;
    let r = Route::from_logits(&logits).unwrap();
    assert_eq!(r.ids, [127, 0, 1, 2, 3, 4, 5, 6]);
    assert!(r.weights[0] > r.weights[1] && (r.weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    logits[9] = f32::NAN;
    assert!(Route::from_logits(&logits).is_err());
    assert!(Route::from_logits(&[0.0; 127]).is_err());
}

#[test]
fn route_validation() {
    let mut r = Route {
        ids: [0, 1, 2, 3, 4, 5, 6, 7],
        weights: [0.125; TOP],
    };
    assert!(r.validate().is_ok());
    for x in [0.0, -0.01, 1.1, f32::INFINITY, f32::NAN] {
        r.weights[0] = x;
        assert!(r.validate().is_err());
    }
    r.weights[0] = 0.125;
    for id in [1, 128] {
        r.ids[0] = id;
        assert!(r.validate().is_err());
    }
}

#[test]
fn activation_and_comparison() {
    assert!((swiglu(&[1.0; INNER], &[2.0; INNER]).unwrap()[0] - 1.4621172).abs() < 1e-6);
    assert!(swiglu(&[f32::INFINITY; INNER], &[0.0; INNER]).is_err());
    let router = Route::from_logits(&[0.0; EXPERTS]).unwrap();
    let reference = Reference {
        ids: [7, 6, 5, 4, 3, 2, 1, 0],
        output: vec![1.0; WIDTH],
    };
    let report = compare(&[1.0; WIDTH], &router, &reference);
    assert_eq!(report["top8_agree"], TOP);
    assert_eq!(report["equal_floats"], WIDTH);
    assert_eq!(report["relative_l2"], 0.0);
    assert_eq!(report["cosine"], 1.0);
}

#[test]
fn reserve_gate_payload() {
    assert_eq!(packed::BYTES, 14_155_776);
    assert_eq!(
        packed::BYTES,
        inferrax::QuantFormat::Int4Affine
            .layout(TOP * 2 * INNER, WIDTH)
            .unwrap()
            .total_bytes
    );
    assert!(args("--pack-gates --cache-mib 20").is_err());
    assert!(args("--pack-gates --cache-mib 21").unwrap().packed);
}
