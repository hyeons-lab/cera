//! Gated live diarization on the real Nemotron-3 model: running the model only where somebody
//! speaks must not change who is heard speaking, and must not run it for the silence between.
//!
//! The committed three-speaker clip is laid twice into quiet room noise with a long gap
//! between, and every utterance is labeled three ways: over all the audio (`push_audio`), over
//! the audio around the clips (`push_audio_gated`, a generous gate) and over just the
//! utterances plus the margin the pipeline allows (a tight gate). The checkpoint's own chunk
//! is 264 encoder frames (21 s) with no lookahead, which is what the app runs, so the gap is
//! long enough to hold whole chunks with nobody in them. The model lives in
//! `~/.leap/models/nemotron3-diarization/` (or `CERA_NEMOTRON3_MODEL`) and the test skips with a
//! message when it is absent (`CERA_REQUIRE_MODEL=1` turns a skip into a failure). Run it with
//! `--release`: the CPU model is slow in a debug build.

#![cfg(feature = "mmap")]

mod common;

use std::path::PathBuf;
use std::time::Instant;

use cera::live_diarizer::Nemotron3LiveDiarizer;
use cera::model::nemotron3_diarization::{Nemotron3Model, StreamingParams};
use cera::speaker_labeler::SpeakerLabelerConfig;

const MODEL: &str = "nemotron3-diarization-q8_0-npu.gguf";
const RATE: usize = 16_000;

fn model() -> Option<Nemotron3Model> {
    let path = std::env::var("CERA_NEMOTRON3_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".leap/models/nemotron3-diarization")
                .join(MODEL)
        });
    if !path.exists() {
        assert!(
            std::env::var("CERA_REQUIRE_MODEL").as_deref() != Ok("1"),
            "CERA_REQUIRE_MODEL=1 but {} is absent",
            path.display()
        );
        eprintln!("{} not found, skipping", path.display());
        return None;
    }
    Some(Nemotron3Model::from_file(&path).unwrap())
}

/// The committed clip: 15.4 s, three speakers taking turns.
fn clip() -> Vec<f32> {
    common::read_wav_f32(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sortformer/clip.wav"),
    )
}

/// The diarizer's own segmentation of the clip (see `audio_pipeline_nemotron3_diarizer.rs`),
/// in ms from the clip's start.
const TURNS: [(f64, f64); 3] = [(480.0, 4160.0), (4960.0, 8240.0), (8480.0, 10640.0)];

/// Quiet room noise, the same every run.
fn room(samples: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..samples)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) as f32 / 32_768.0 - 1.0) * 0.001
        })
        .collect()
}

struct Scene {
    pcm: Vec<f32>,
    /// `(id, start_ms, end_ms)` of each utterance, on the stream's clock.
    utterances: Vec<(u64, f64, f64)>,
    /// Each clip's span in samples.
    clips: Vec<(u64, u64)>,
}

fn scene() -> Scene {
    let clip = clip();
    let mut pcm = room(4 * RATE, 1);
    let mut utterances = Vec::new();
    let mut clips = Vec::new();
    for copy in 0..2u64 {
        let at = pcm.len() as u64;
        for (i, &(s, e)) in TURNS.iter().enumerate() {
            let t0 = at as f64 / 16.0;
            utterances.push((copy * 10 + i as u64, t0 + s, t0 + e));
        }
        pcm.extend_from_slice(&clip);
        clips.push((at, pcm.len() as u64));
        pcm.extend(room(if copy == 0 { 50 } else { 6 } * RATE, 2 + copy as u32));
    }
    Scene {
        pcm,
        utterances,
        clips,
    }
}

struct Outcome {
    /// Speaker slot of each utterance, by id.
    speakers: Vec<(u64, Option<usize>)>,
    seconds: f64,
    frames: usize,
    skipped: usize,
}

/// Feed the scene in 0.5 s pieces, as the app does, with the utterances registered up front.
fn run(
    m: &Nemotron3Model,
    params: &StreamingParams,
    scene: &Scene,
    voiced: Option<&dyn Fn(u64, u64) -> bool>,
) -> Outcome {
    let mut d =
        Nemotron3LiveDiarizer::new(m, params.clone(), SpeakerLabelerConfig::default()).unwrap();
    for &(id, s, e) in &scene.utterances {
        d.add_utterance(id, s, e);
    }
    let mut speakers = Vec::new();
    let mut take = |done: Vec<cera::speaker_labeler::LabeledUtterance<8>>| {
        speakers.extend(done.into_iter().map(|u| (u.id, u.label.map(|l| l.speaker))));
    };
    let t = Instant::now();
    for piece in scene.pcm.chunks(RATE / 2) {
        match voiced {
            Some(v) => d.push_audio_gated(piece, v).unwrap(),
            None => d.push_audio(piece).unwrap(),
        };
        take(d.poll());
    }
    take(d.finish().unwrap());
    let seconds = t.elapsed().as_secs_f64();
    speakers.sort();
    Outcome {
        speakers,
        seconds,
        frames: d.live().frames_emitted(),
        skipped: d.live().frames_skipped(),
    }
}

/// Whether `[a, b)` touches any of `spans` widened by `margin` samples.
fn near(spans: &[(u64, u64)], margin: u64, a: u64, b: u64) -> bool {
    spans
        .iter()
        .any(|&(s, e)| s.saturating_sub(margin) < b && a < e + margin)
}

/// The scene under one set of streaming parameters, run the three ways; returns the chunk size
/// in frames and the three outcomes.
fn compare(m: &Nemotron3Model, params: &StreamingParams) -> (usize, [Outcome; 3]) {
    let scene = scene();
    let all = run(m, params, &scene, None);
    let clips = scene.clips.clone();
    let generous = run(
        m,
        params,
        &scene,
        Some(&move |a, b| near(&clips, 4_800, a, b)),
    );
    // What the pipeline's gate allows: each utterance, 200 ms of pre-roll, the margin.
    let spans: Vec<(u64, u64)> = scene
        .utterances
        .iter()
        .map(|&(_, s, e)| (((s - 200.0) * 16.0) as u64, (e * 16.0) as u64))
        .collect();
    let tight = run(
        m,
        params,
        &scene,
        Some(&move |a, b| near(&spans, 160 * 16, a, b)),
    );
    let chunk_frames = params.chunk_len * 8;
    eprintln!(
        "chunk {chunk_frames} frames ({:.2} s), stream {:.1} s, {} utterances",
        chunk_frames as f64 / 100.0,
        scene.pcm.len() as f64 / 16_000.0,
        scene.utterances.len()
    );
    for (name, o) in [
        ("all audio", &all),
        ("generous gate", &generous),
        ("tight gate", &tight),
    ] {
        eprintln!(
            "  {name:14} {:6.2} s of model time, {} of {} frames skipped; speakers {:?}",
            o.seconds, o.skipped, o.frames, o.speakers
        );
    }
    (chunk_frames, [all, generous, tight])
}

fn check(chunk_frames: usize, [all, generous, tight]: &[Outcome; 3]) {
    // Every run covers the whole stream.
    assert_eq!(all.frames, generous.frames);
    assert_eq!(all.frames, tight.frames);
    assert_eq!(all.skipped, 0);
    // The labels do not move when the model leaves out the silence around the speech.
    assert_eq!(
        all.speakers, generous.speakers,
        "generous gate changed a label"
    );
    assert_eq!(all.speakers, tight.speakers, "tight gate changed a label");
    assert!(
        all.speakers.iter().all(|&(_, s)| s.is_some()),
        "{:?}",
        all.speakers
    );
    // And the model did not run for the room: two whole 21 s chunks fit in the 50 s gap.
    assert!(
        tight.skipped >= 2 * chunk_frames,
        "{} of {} frames skipped",
        tight.skipped,
        tight.frames
    );
    assert!(generous.skipped > 0);
}

/// The checkpoint's own parameters: what the app runs.
#[test]
fn the_model_runs_only_where_somebody_speaks_and_the_labels_stay() {
    let Some(m) = model() else { return };
    let (chunk_frames, outcomes) = compare(&m, m.default_streaming());
    check(chunk_frames, &outcomes);
}

/// One run with the pipeline's tight gate and the early step on or off: who each utterance was
/// labeled as, and how long after its end (in seconds of audio fed) the label arrived.
struct Labelled {
    speakers: Vec<(u64, Option<usize>)>,
    /// `(id, seconds from the utterance's end to its label)`, in id order.
    waits: Vec<(u64, f64)>,
    seconds: f64,
    frames: usize,
}

fn run_early(m: &Nemotron3Model, params: &StreamingParams, scene: &Scene, early: bool) -> Labelled {
    let mut d =
        Nemotron3LiveDiarizer::new(m, params.clone(), SpeakerLabelerConfig::default()).unwrap();
    d.set_early_step(early);
    for &(id, s, e) in &scene.utterances {
        d.add_utterance(id, s, e);
    }
    let spans: Vec<(u64, u64)> = scene
        .utterances
        .iter()
        .map(|&(_, s, e)| (((s - 200.0) * 16.0) as u64, (e * 16.0) as u64))
        .collect();
    let voiced = move |a: u64, b: u64| near(&spans, 160 * 16, a, b);
    let end_ms: std::collections::HashMap<u64, f64> =
        scene.utterances.iter().map(|&(id, _, e)| (id, e)).collect();
    let (mut speakers, mut waits) = (Vec::new(), Vec::new());
    let mut take = |done: Vec<cera::speaker_labeler::LabeledUtterance<8>>, fed: usize| {
        for u in done {
            speakers.push((u.id, u.label.map(|l| l.speaker)));
            waits.push((u.id, fed as f64 / RATE as f64 - end_ms[&u.id] / 1000.0));
        }
    };
    let t = Instant::now();
    let mut fed = 0;
    for piece in scene.pcm.chunks(RATE / 2) {
        fed += piece.len();
        d.push_audio_gated(piece, &voiced).unwrap();
        take(d.poll(), fed);
    }
    take(d.finish().unwrap(), fed);
    let seconds = t.elapsed().as_secs_f64();
    speakers.sort();
    waits.sort_by_key(|&(id, _)| id);
    Labelled {
        speakers,
        waits,
        seconds,
        frames: d.live().frames_emitted(),
    }
}

/// The early step labels a line a moment after the speakers pause, where the 21 s window would
/// have held it for up to 21 s, and it does not change who is heard speaking.
#[test]
fn an_early_step_labels_a_line_soon_after_the_pause_and_the_labels_stay() {
    let Some(m) = model() else { return };
    let scene = scene();
    let params = m.default_streaming();
    let all = run(&m, params, &scene, None);
    let window = run_early(&m, params, &scene, false);
    let early = run_early(&m, params, &scene, true);
    for (name, o) in [("window only", &window), ("early step", &early)] {
        let waits: Vec<String> = o
            .waits
            .iter()
            .map(|(i, w)| format!("{i}: {w:.1}"))
            .collect();
        eprintln!(
            "  {name:12} {:6.2} s of model time, speakers {:?}\n               label wait after the line ends (s): {}",
            o.seconds,
            o.speakers,
            waits.join(", ")
        );
    }
    // The same speakers as over all the audio, with the window only and with early steps.
    assert_eq!(
        all.speakers, window.speakers,
        "the window run moved a label"
    );
    assert_eq!(all.speakers, early.speakers, "an early step moved a label");
    assert_eq!(all.frames, early.frames);
    // The last line of each clip is labeled within the pause, the margin and a piece of audio.
    for last in [2u64, 12] {
        let w = early.waits.iter().find(|&&(id, _)| id == last).unwrap().1;
        assert!(w < 3.5, "line {last} waited {w:.1} s");
    }
    // Every line is labeled in the first conversation pause, long before the window closes.
    assert!(
        early.waits.iter().all(|&(_, w)| w < 10.0),
        "{:?}",
        early.waits
    );
}
