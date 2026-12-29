//! The command-line tool: a model as JSON in, a verdict per traversal model out.

use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A quad in the plane x = 0 facing +x, and a quad in y = 0 that it cuts into two halves.
/// Split node on x = 0: the half behind is in the `behind` child, the quad and the other half
/// in the `front` child. Correct under H0.
const MODEL: &str = r#"{
  "format": "order-check-model/1",
  "vertices": [[0,-1,-1],[0,1,-1],[0,1,1],[0,-1,1],
               [-1,0,-1],[0,0,-1],[0,0,1],[-1,0,1],
               [0,0,-1],[1,0,-1],[1,0,1],[0,0,1]],
  "polygons": [{"verts": [0,1,2,3],   "plane": [1,0,0,0],  "translucent": true},
               {"verts": [4,5,6,7],   "plane": [0,-1,0,0], "translucent": true},
               {"verts": [8,9,10,11], "plane": [0,-1,0,0], "translucent": true}],
  "nodes": [{"type": 4, "a": 0},
            {"type": 1, "a": 2, "b": 3, "plane": [1,0,0,0], "list": [], "before": 0},
            {"type": 0, "list": [1]},
            {"type": 0, "list": [0, 2]}],
  "subobj_node": [0]
}"#;

fn run(args: &[&str]) -> (i32, String) {
    // the tests run side by side: each call has its own file
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!("order_check_cli_{}_{}.json", std::process::id(), CALLS.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&path, MODEL).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_order_check")).arg(&path).args(args).output().unwrap();
    std::fs::remove_file(&path).unwrap();
    (out.status.code().unwrap(), String::from_utf8(out.stdout).unwrap())
}

#[test]
fn a_correct_tree_passes_under_the_model_it_was_built_for() {
    let (code, text) = run(&[]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("hard 0") && text.contains("structure 0"), "{text}");
}

#[test]
fn the_same_tree_fails_under_another_child_order() {
    let (code, text) = run(&["--front-first"]);
    assert_eq!(code, 1, "{text}");
    assert!(!text.contains("hard 0"), "{text}");
}

#[test]
fn the_sweep_lists_every_traversal_model_and_h0_is_among_the_clean_ones() {
    let (code, text) = run(&["--sweep"]);
    assert_eq!(code, 0, "{text}");
    let rows: Vec<&str> = text.lines().filter(|l| l.contains("hard ")).collect();
    assert_eq!(rows.len(), 8, "{text}");
    assert!(rows[0].contains("d_sign +1") && rows[0].contains("behind-first") && rows[0].contains("hard 0"), "{text}");
    assert!(rows.iter().any(|r| !r.contains("hard 0")), "{text}");
}

#[test]
fn the_grazing_limit_is_an_option_from_0_to_a_tenth() {
    assert_eq!(run(&["--graze", "0.01"]).0, 0);
    assert_eq!(run(&["--graze", "0.5"]).0, 2);
}

#[test]
fn a_file_that_is_not_a_model_is_an_error() {
    let out = Command::new(env!("CARGO_BIN_EXE_order_check")).arg("no_such_file.json").output().unwrap();
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn rays_are_cast_on_request_and_agree_with_the_certificate() {
    let (code, text) = run(&["--rays"]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("ray errors 0"), "{text}");
    let (code, text) = run(&["--rays", "--front-first"]);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("ray errors ") && !text.contains("ray errors 0"), "{text}");
    assert!(!run(&[]).1.contains("ray errors"));
}
