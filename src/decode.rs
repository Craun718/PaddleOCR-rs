use log::{info, warn};
use crate::error::PaddleOcrError;

/// Parse and validate a PaddleOCR character dictionary against the model's
/// output class count.
///
/// PaddleOCR CTC recognition models reserve class `0` for the CTC blank token,
/// classes `1..=dict_len` for lines in the dictionary file, and optionally a
/// trailing space class at index `dict_len + 1` (even if the dictionary file
/// already contains a space entry earlier, as in PP-OCRv4 `en_us`).
///
/// - When `model_classes == 0` (unknown/dynamic output dimension), the parsed
///   dictionary is returned as-is.
/// - When `dict_len + 1 == model_classes`, the parsed dictionary matches the
///   model output directly.
/// - When `dict_len + 2 == model_classes`, a trailing `" "` token is appended
///   to match the PaddleOCR CTC trailing-space class.
/// - Any other mismatch returns [`PaddleOcrError::Decoding`].
pub(crate) fn build_keys(keys_data: &[u8], model_classes: usize) -> Result<Vec<String>, PaddleOcrError> {
    let keys_str = std::str::from_utf8(keys_data)?;
    let mut keys: Vec<String> = keys_str.lines().map(|s| s.to_string()).collect();

    if model_classes == 0 {
        warn!(
            "[ocr] model output class count is dynamic/unknown; using {} dictionary entries as-is",
            keys.len()
        );
        return Ok(keys);
    }

    if keys.len() + 1 == model_classes {
        return Ok(keys);
    }

    if keys.len() + 2 == model_classes {
        info!(
            "[ocr] keys({}) + 1(blank) + 1(trailing space) == model_classes({}); appending trailing space token",
            keys.len(),
            model_classes
        );
        keys.push(" ".to_string());
        return Ok(keys);
    }

    Err(PaddleOcrError::Decoding {
        message: format!(
            "dictionary size mismatch: keys({}) + 1(blank) = {}, expected {} (or {} with trailing space token)",
            keys.len(),
            keys.len() + 1,
            model_classes,
            model_classes.saturating_sub(1),
        ),
    })
}

/// Result of CTC decoding containing the recognized text and confidence score.
///
/// Produced by the CTC greedy decoder from raw model output probabilities.
///
/// # Example
///
/// ```ignore
/// // Typically obtained from OcrEngine::recognize_text
/// let decoded = engine.recognize_text(&image, &region)?;
/// println!("Text: {}, Score: {:.2}", decoded.text, decoded.score);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct DecodedText {
    /// The decoded text string.
    pub text: String,
    /// Average confidence score of the recognized characters in `[0.0, 1.0]`.
    pub score: f32,
}

/// CTC (Connectionist Temporal Classification) greedy decoder.
///
/// Decodes the raw probability output from the recognition model into text by:
/// 1. Taking the argmax at each timestep
/// 2. Collapsing repeated characters
/// 3. Removing the blank token (index 0)
/// 4. Computing the average confidence of kept characters
///
/// # Arguments
///
/// * `probs` — Model output probabilities, shape `[timesteps, num_classes]`.
///   Each inner vector is the softmax output for one timestep.
/// * `keys` — Character dictionary, one character per element. Index 0 is
///   reserved for the blank token; `keys[0]` maps to class index 1.
///
/// # Returns
///
/// A [`DecodedText`] with the recognized text and average confidence score.
///
/// # Example
///
/// ```ignore
/// use paddleocr_rs_onnx::decode::ctc_decode;
///
/// // Simulated model output: 3 timesteps, 5 classes (blank + 4 chars)
/// let probs = vec![
///     vec![0.1, 0.7, 0.1, 0.05, 0.05],  // timestep 0 -> 'H'
///     vec![0.05, 0.05, 0.8, 0.05, 0.05], // timestep 1 -> 'i'
///     vec![0.9, 0.02, 0.02, 0.03, 0.03], // timestep 2 -> blank
/// ];
/// let keys = vec!["H".into(), "i".into(), "!".into(), "x".into()];
/// let result = ctc_decode(&probs, &keys);
/// assert_eq!(result.text, "Hi");
/// ```
pub fn ctc_decode(probs: &[Vec<f32>], keys: &[String]) -> DecodedText {
    let blank_idx = 0;
    let mut text = String::new();
    let mut prev_char_idx = blank_idx;
    let mut dropped = 0u32;
    let mut confidences = Vec::new();

    for timestep in probs {
        let (max_idx, max_prob) = timestep
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap_or((blank_idx, 0.0));

        if max_idx != blank_idx && max_idx != prev_char_idx {
            let keys_idx = max_idx - 1;
            if let Some(token) = keys.get(keys_idx) {
                text.push_str(token);
                confidences.push(max_prob);
            } else {
                dropped += 1;
            }
        }
        prev_char_idx = max_idx;
    }

    if dropped > 0 {
        warn!(
            "[ctc_decode] dropped {} out-of-range indices (keys: {}, max max_idx seen: {}).",
            dropped,
            keys.len(),
            probs.iter()
                .flat_map(|t| t.iter().enumerate())
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .map(|(idx, _)| idx)
                .unwrap_or(0),
        );
    }

    let score = if confidences.is_empty() {
        0.0
    } else {
        confidences.iter().sum::<f32>() / confidences.len() as f32
    };

    DecodedText { text, score }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_hot(num_classes: usize, idx: usize) -> Vec<f32> {
        let mut v = vec![0.0; num_classes];
        v[idx] = 1.0;
        v
    }

    #[test]
    fn build_keys_exact_match() {
        let dict = "a\nb\nc\n";
        let keys = build_keys(dict.as_bytes(), 4).unwrap();
        assert_eq!(keys, vec!["a", "b", "c"]);
    }

    #[test]
    fn build_keys_appends_trailing_space_when_dict_lacks_one() {
        // Matches PP-OCRv4 zh_cn (6623/6625), PP-OCRv5 mobile (18383/18385), PP-OCRv6 tiny (6904/6906)
        let dict = "a\nb\nc\n";
        let keys = build_keys(dict.as_bytes(), 5).unwrap();
        assert_eq!(keys, vec!["a", "b", "c", " "]);
    }

    #[test]
    fn build_keys_appends_trailing_space_even_when_space_already_present() {
        // Matches PP-OCRv4 en_us (95 dict lines including a space line, 97 output classes)
        let mut lines: Vec<String> = (0..94).map(|i| format!("c{i}")).collect();
        lines.insert(10, " ".to_string());
        let dict = lines.join("\n");
        let keys = build_keys(dict.as_bytes(), 97).unwrap();
        assert_eq!(keys.len(), 96);
        assert_eq!(keys[10], " ");
        assert_eq!(keys[95], " ");
    }

    #[test]
    fn build_keys_allows_dynamic_model_classes() {
        let dict = "a\nb\n";
        let keys = build_keys(dict.as_bytes(), 0).unwrap();
        assert_eq!(keys, vec!["a", "b"]);
    }

    #[test]
    fn build_keys_rejects_mismatched_dictionary() {
        let dict = "a\nb\nc\n";
        assert!(matches!(
            build_keys(dict.as_bytes(), 3),
            Err(PaddleOcrError::Decoding { .. })
        ));
        assert!(matches!(
            build_keys(dict.as_bytes(), 6),
            Err(PaddleOcrError::Decoding { .. })
        ));
    }

    #[test]
    fn ctc_decode_decodes_trailing_space_class() {
        // Simulate dictionary with existing space at index 0 (class 1) and trailing space at index 4 (class 5)
        let dict = " \nH\ni\n!\n";
        let keys = build_keys(dict.as_bytes(), 6).unwrap();
        let probs = vec![
            one_hot(6, 2), // H
            one_hot(6, 3), // i
            one_hot(6, 5), // trailing space class (index 5 -> keys[4])
            one_hot(6, 4), // !
        ];
        let decoded = ctc_decode(&probs, &keys);
        assert_eq!(decoded.text, "Hi !");
        assert!((decoded.score - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ctc_decode_regression_official_class_counts() {
        for (dict_len, model_classes, has_inner_space) in [
            (95usize, 97usize, true),    // PP-OCRv4 en_us
            (6623, 6625, false),         // PP-OCRv4 zh_cn
            (18383, 18385, false),       // PP-OCRv5 mobile
            (6904, 6906, false),         // PP-OCRv6 tiny
        ] {
            let mut lines: Vec<String> = (0..dict_len).map(|i| format!("x{i}")).collect();
            if has_inner_space {
                lines[0] = " ".to_string();
            }
            lines[1] = "H".to_string();
            lines[2] = "i".to_string();
            let dict = lines.join("\n");
            let keys = build_keys(dict.as_bytes(), model_classes).unwrap();
            assert_eq!(keys.len() + 1, model_classes);

            let trailing_space_class = model_classes - 1;
            let probs = vec![
                one_hot(model_classes, 2), // H
                one_hot(model_classes, trailing_space_class),
                one_hot(model_classes, 3), // i
            ];
            let decoded = ctc_decode(&probs, &keys);
            assert_eq!(decoded.text, "H i");
        }
    }
}
