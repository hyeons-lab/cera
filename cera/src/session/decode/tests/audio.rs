use super::*;
use crate::audio_engine::InterleaveCadence;
use crate::model::audio_decoder::{
    AudioAccelerator, AudioDecoderWeights, CodebookWeights, DecoderConfig, DepthformerConfig,
    DetokenizerConfig, DetokenizerWeights,
};
use crate::model::weights::MmapWeight;
use crate::session::AudioOutputMode;

#[derive(Default)]
struct EndAudio {
    frames: AtomicUsize,
    releases: AtomicUsize,
}

impl AudioAccelerator for EndAudio {
    fn sample_audio_frame(&self, _: &[f32], _: f32, _: usize) -> [i32; 8] {
        self.frames.fetch_add(1, Ordering::Relaxed);
        [crate::audio_engine::AUDIO_END_CODE; 8]
    }
    fn detokenize_to_spectrum(&self, _: &DetokenizerWeights, _: &[i32]) -> Vec<f32> {
        panic!("an end frame must not be detokenized")
    }
    fn reset_depthformer(&self) {}
    fn reset_detokenizer(&self) {}
    fn supports_depthformer(&self) -> bool {
        true
    }
    fn release_session(&self) {
        self.releases.fetch_add(1, Ordering::Relaxed);
    }
}

fn weight() -> MmapWeight {
    MmapWeight::from_owned_f32(vec![0.0; 4], 2, 2)
}

fn codebook() -> CodebookWeights {
    CodebookWeights {
        embedding: weight(),
        norm: vec![1.0; 2],
        to_logits: weight(),
    }
}

/// Attach a vocoder whose CPU weights are valid allocation shapes but are never
/// executed, plus a GPU backend whose every frame ends the audio turn.
fn attach_end_vocoder(session: &mut Session, interleave: InterleaveCadence) -> Arc<EndAudio> {
    session.attach_vocoder(
        Arc::new(AudioDecoderWeights {
            lfm3a_gen: false,
            depthformer_config: DepthformerConfig {
                n_layer: 0,
                n_embd: 2,
                n_head: 1,
                n_head_kv: 1,
                n_embd_head: 2,
                ffn_dim: 2,
                rms_norm_eps: 1e-5,
                rope_freq_base: 10_000.0,
                max_seq_len: 16,
            },
            decoder_config: DecoderConfig {
                n_codebook: 8,
                n_vocab: 2,
                n_embd: 2,
                rms_norm_eps: 1e-5,
            },
            depthformer_layers: vec![],
            depth_linear_w: weight(),
            depth_linear_b: vec![0.0; 2],
            depth_embeddings: vec![],
            audio_embedding: codebook(),
            interleave,
            sampling_defaults:
                crate::model::audio_decoder::AudioSamplingDefaults::default_for_lfm3a(false),
        }),
        Arc::new(DetokenizerWeights {
            config: DetokenizerConfig {
                n_layer: 0,
                n_embd: 2,
                n_head: 1,
                n_head_kv: 1,
                n_embd_head: 2,
                ffn_dim: 2,
                d_conv: 2,
                rms_norm_eps: 1e-5,
                rope_freq_base: 10_000.0,
                swa_window_size: 8,
                n_codes: 8,
                n_fft: 4,
                hop_length: 2,
                sample_rate: 16_000,
                layer_is_conv: vec![],
            },
            output_norm: vec![1.0; 2],
            emb_weight: weight(),
            lin_w: weight(),
            lin_b: vec![0.0; 2],
            layers: vec![],
            lfm3_fsq: None,
        }),
    );
    let backend = Arc::new(EndAudio::default());
    session.attach_audio_accelerator(backend.clone());
    backend
}

#[test]
fn actual_audio_end_path_does_not_claim_a_text_turn_boundary() {
    let (_, mut active) =
        ScriptModel::session(vec![0, crate::audio_engine::TOKEN_AUDIO_START], false, 128);
    active.append_tokens(&[3]).unwrap();
    active.config.gpu_depthformer = true;
    // The scripted audio backend ends its first frame. CPU weights are valid
    // allocation shapes and are deliberately never executed in this control.
    let backend = attach_end_vocoder(&mut active, InterleaveCadence::default());
    let mut sink = Sink::default();
    let observed = active.generate_observed(&opts(), &mut sink);
    assert_eq!(observed.observation, DecodeObservation::Audio);
    let summary = observed.result.unwrap();
    assert_eq!(summary.finish_reason, FinishReason::Stop);
    assert_eq!(summary.tokens_generated, 0);
    assert!(sink.tokens.is_empty());
    assert_eq!(sink.done, [FinishReason::Stop]);
    assert_eq!(
        resident(&active),
        [3, crate::audio_engine::TOKEN_AUDIO_START]
    );
    assert_eq!(active.position(), 2);
    assert_eq!(backend.frames.load(Ordering::Relaxed), 1);
    assert_eq!(backend.releases.load(Ordering::Relaxed), 1);
}

#[test]
fn session_passes_vocoder_sampling_defaults_to_accelerator() {
    #[derive(Default)]
    struct RecordingAudio {
        seen: std::sync::Mutex<Vec<(f32, usize)>>,
    }
    impl AudioAccelerator for RecordingAudio {
        fn sample_audio_frame(&self, _: &[f32], temp: f32, top_k: usize) -> [i32; 8] {
            self.seen.lock().unwrap().push((temp, top_k));
            [crate::audio_engine::AUDIO_END_CODE; 8]
        }
        fn detokenize_to_spectrum(&self, _: &DetokenizerWeights, _: &[i32]) -> Vec<f32> {
            panic!("an end frame must not be detokenized")
        }
        fn reset_depthformer(&self) {}
        fn reset_detokenizer(&self) {}
        fn supports_depthformer(&self) -> bool {
            true
        }
    }

    let (_, mut active) =
        ScriptModel::session(vec![0, crate::audio_engine::TOKEN_AUDIO_START], false, 128);
    active.append_tokens(&[3]).unwrap();
    active.config.gpu_depthformer = true;
    let mut sampling_defaults =
        crate::model::audio_decoder::AudioSamplingDefaults::default_for_lfm3a(false);
    sampling_defaults.temperature = Some(0.95);
    sampling_defaults.top_k = Some(64);
    active.attach_vocoder(
        Arc::new(AudioDecoderWeights {
            lfm3a_gen: false,
            depthformer_config: DepthformerConfig {
                n_layer: 0,
                n_embd: 2,
                n_head: 1,
                n_head_kv: 1,
                n_embd_head: 2,
                ffn_dim: 2,
                rms_norm_eps: 1e-5,
                rope_freq_base: 10_000.0,
                max_seq_len: 16,
            },
            decoder_config: DecoderConfig {
                n_codebook: 8,
                n_vocab: 2,
                n_embd: 2,
                rms_norm_eps: 1e-5,
            },
            depthformer_layers: vec![],
            depth_linear_w: weight(),
            depth_linear_b: vec![0.0; 2],
            depth_embeddings: vec![],
            audio_embedding: codebook(),
            interleave: InterleaveCadence::default(),
            sampling_defaults,
        }),
        Arc::new(DetokenizerWeights {
            config: DetokenizerConfig {
                n_layer: 0,
                n_embd: 2,
                n_head: 1,
                n_head_kv: 1,
                n_embd_head: 2,
                ffn_dim: 2,
                d_conv: 2,
                rms_norm_eps: 1e-5,
                rope_freq_base: 10_000.0,
                swa_window_size: 8,
                n_codes: 8,
                n_fft: 4,
                hop_length: 2,
                sample_rate: 16_000,
                layer_is_conv: vec![],
            },
            output_norm: vec![1.0; 2],
            emb_weight: weight(),
            lin_w: weight(),
            lin_b: vec![0.0; 2],
            layers: vec![],
            lfm3_fsq: None,
        }),
    );
    let backend = Arc::new(RecordingAudio::default());
    active.attach_audio_accelerator(backend.clone());
    let mut sink = Sink::default();
    let observed = active.generate_observed(&opts(), &mut sink);
    assert_eq!(observed.observation, DecodeObservation::Audio);
    observed.result.unwrap();
    let seen = backend.seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!((seen[0].0 - 0.95).abs() < 1e-6);
    assert_eq!(seen[0].1, 64);
}

/// Run 8 scripted text tokens through a session that carries a vocoder and
/// return how many audio frames the backend was asked for.
fn frames_for(predictions: Vec<u32>, cadence: InterleaveCadence, mode: AudioOutputMode) -> usize {
    let (_, mut active) = ScriptModel::session(predictions, false, 128);
    active.append_tokens(&[3]).unwrap();
    active.config.gpu_depthformer = true;
    let backend = attach_end_vocoder(&mut active, cadence);
    let mut sink = Sink::default();
    let opts = GenerateOpts {
        audio_mode: mode,
        ..opts()
    };
    active.generate(&opts, &mut sink).unwrap();
    backend.frames.load(Ordering::Relaxed)
}

/// Interleaved turns switch to audio after the vocoder's declared text budget,
/// not a hard-coded 6.
#[test]
fn interleaved_switches_to_audio_at_the_vocoders_declared_text_budget() {
    let text = vec![3; 32];
    // 8 text tokens allowed. A budget of 3 switches after tokens 3 and 6; the
    // default budget of 6 switches once.
    let cadence = InterleaveCadence { text: 3, audio: 9 };
    assert_eq!(
        frames_for(text.clone(), cadence, AudioOutputMode::Interleaved),
        2
    );
    assert_eq!(
        frames_for(
            text,
            InterleaveCadence::default(),
            AudioOutputMode::Interleaved
        ),
        1
    );
}

/// The regression: a text answer from a session that merely *has* a vocoder must
/// not be cut into audio rounds. Before `AudioOutputMode`, this switched to audio
/// after 6 tokens and corrupted the context (ASR came back as junk after the
/// first clause).
#[test]
fn text_turns_never_switch_to_audio_unless_interleaved() {
    let cadence = InterleaveCadence { text: 3, audio: 9 };
    for mode in [AudioOutputMode::Sequential, AudioOutputMode::TextOnly] {
        assert_eq!(frames_for(vec![3; 32], cadence, mode), 0, "{mode:?}");
    }
    // The default is the safe one.
    assert_eq!(
        GenerateOpts::default().audio_mode,
        AudioOutputMode::Sequential
    );
}

/// `TextOnly` never touches the decoder: an `<|audio_start|>` token is only a
/// token. `Sequential` (TTS) follows the model into audio when it emits one.
#[test]
fn audio_start_is_honored_by_sequential_but_not_text_only() {
    let script = vec![0, crate::audio_engine::TOKEN_AUDIO_START];
    let cadence = InterleaveCadence::default();
    assert_eq!(
        frames_for(script.clone(), cadence, AudioOutputMode::Sequential),
        1
    );
    assert_eq!(frames_for(script, cadence, AudioOutputMode::TextOnly), 0);
}

#[derive(Default)]
struct CyclingAudio {
    frames: AtomicUsize,
}

impl AudioAccelerator for CyclingAudio {
    fn sample_audio_frame(&self, _: &[f32], _: f32, _: usize) -> [i32; 8] {
        self.frames.fetch_add(1, Ordering::Relaxed);
        [0; 8]
    }
    fn detokenize_to_spectrum(&self, _: &DetokenizerWeights, _: &[i32]) -> Vec<f32> {
        vec![0.0; 6]
    }
    fn reset_depthformer(&self) {}
    fn reset_detokenizer(&self) {}
    fn supports_depthformer(&self) -> bool {
        true
    }
}

struct MultiRoundAudioModel(Arc<ScriptModel>);

impl Model for MultiRoundAudioModel {
    fn config(&self) -> &ModelConfig {
        self.0.config()
    }
    fn forward(&self, tokens: &[u32], pos: usize, state: &mut InferenceState) -> Vec<f32> {
        self.0.forward(tokens, pos, state)
    }
    fn forward_embedding(
        &self,
        tokens: &[u32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        self.0.forward_embedding(tokens, pos, state)
    }
    fn forward_hidden_from_embedding(
        &self,
        _embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        // ScriptModel::forward ignores token ids (outside Stop check) and expects a 1-token
        // slice so `state.seq_len` advances past `pos` in sync with real embedding steps.
        self.0.forward(&[3], pos, state);
        vec![0.0; self.0.config().hidden_size]
    }
    fn forward_from_embedding(
        &self,
        _embedding: &[f32],
        pos: usize,
        state: &mut InferenceState,
    ) -> Vec<f32> {
        // Advance `ScriptModel::state.seq_len` past `pos` and read scripted logits for `seq_len`.
        self.0.forward(&[3], pos, state)
    }
}

fn assert_interleaved_round_trip_resumes_text_after_audio_cadence(temperature: f32) {
    // Prediction table indexed by `state.seq_len`:
    // prefill token 3 at pos 0 -> seq_len 1 -> token 0 (text #1)
    // pos 1 (tok 0) -> seq_len 2 -> token 1 (text #2)
    // pos 2 (tok 1) -> seq_len 3 -> token 0 (text #3, triggers 2 audio frames)
    // forward_embedding at pos 3 -> seq_len 4; forward_hidden_from_embedding at pos 4 -> seq_len 5
    // forward_from_embedding at pos 5 -> seq_len 6 -> returns token 1 (resumed text #4)
    // pos 6 (tok 1) -> seq_len 7 -> token 2 (<eos>)
    let predictions = vec![0, 0, 1, 0, 0, 0, 1, 2];
    let (core, original) = ScriptModel::session(predictions, false, 128);
    let model = Arc::new(MultiRoundAudioModel(core));
    let mut session = Session::new(
        model,
        original.tokenizer_arc(),
        ModalityCapabilities {
            text_in: true,
            text_out: true,
            audio_in: false,
            audio_out: true,
            image_in: false,
        },
        original.config.clone(),
    )
    .unwrap();
    session.config.gpu_depthformer = true;
    session.append_tokens(&[3]).unwrap();

    let dec_w = AudioDecoderWeights {
        lfm3a_gen: false,
        depthformer_config: DepthformerConfig {
            n_layer: 0,
            n_embd: 2,
            n_head: 1,
            n_head_kv: 1,
            n_embd_head: 2,
            ffn_dim: 2,
            rms_norm_eps: 1e-5,
            rope_freq_base: 10_000.0,
            max_seq_len: 16,
        },
        decoder_config: DecoderConfig {
            n_codebook: 8,
            n_vocab: 2,
            n_embd: 2,
            rms_norm_eps: 1e-5,
        },
        depthformer_layers: vec![],
        depth_linear_w: weight(),
        depth_linear_b: vec![0.0; 2],
        depth_embeddings: vec![],
        audio_embedding: codebook(),
        interleave: InterleaveCadence { text: 3, audio: 2 },
        sampling_defaults: crate::model::audio_decoder::AudioSamplingDefaults::default_for_lfm3a(
            false,
        ),
    };
    let detok_w = DetokenizerWeights {
        config: DetokenizerConfig {
            n_layer: 0,
            n_embd: 2,
            n_head: 1,
            n_head_kv: 1,
            n_embd_head: 2,
            ffn_dim: 2,
            d_conv: 2,
            rms_norm_eps: 1e-5,
            rope_freq_base: 10_000.0,
            swa_window_size: 8,
            n_codes: 8,
            n_fft: 4,
            hop_length: 2,
            sample_rate: 16_000,
            layer_is_conv: vec![],
        },
        output_norm: vec![1.0; 2],
        emb_weight: weight(),
        lin_w: weight(),
        lin_b: vec![0.0; 2],
        layers: vec![],
        lfm3_fsq: None,
    };
    session.attach_vocoder(Arc::new(dec_w), Arc::new(detok_w));
    let accel = Arc::new(CyclingAudio::default());
    session.attach_audio_accelerator(accel.clone());

    let mut sink = Sink::default();
    let interleaved_opts = GenerateOpts {
        temperature,
        audio_mode: AudioOutputMode::Interleaved,
        ..opts()
    };
    let summary = session.generate(&interleaved_opts, &mut sink).unwrap();
    assert_eq!(summary.finish_reason, FinishReason::Stop);
    assert_eq!(accel.frames.load(Ordering::Relaxed), 2);
    assert_eq!(sink.tokens, [0, 1, 0, 1]);
}

/// Greedy (`temperature = 0.0`) interleaved turns must advance through full
/// `cadence.audio` frame rounds and resume text from `forward_from_embedding`.
#[test]
fn greedy_interleaved_round_trip_resumes_text_after_audio_cadence() {
    assert_interleaved_round_trip_resumes_text_after_audio_cadence(0.0);
}

/// Sampled (`temperature = 0.7`) interleaved turns must likewise step through full
/// `cadence.audio` frame rounds and resume text without stalling.
#[test]
fn sampled_interleaved_round_trip_resumes_text_after_audio_cadence() {
    assert_interleaved_round_trip_resumes_text_after_audio_cadence(0.7);
}
