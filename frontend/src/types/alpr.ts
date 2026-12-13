export interface CharacterPrediction {
  position: number;
  char: string;
  confidence: number;
  bbox?: [number, number, number, number] | null;
}

export interface FrameQualityMetrics {
  frame_index: number;
  track_id: number;
  sharpness_laplacian: number;
  brightness: number;
  contrast: number;
  quality_score: number;
  category: "High" | "Medium" | "Low";
  selected: boolean;
  rejection_reason?: string | null;
  crop_before_b64?: string | null;
}

export interface FrameOCRResult {
  frame_index: number;
  track_id: number;
  engine: string;
  raw_text: string;
  normalized_text: string;
  overall_confidence: number;
  characters: CharacterPrediction[];
}

export interface UncertainPosition {
  position: number;
  candidates: Record<string, number>;
  top_char: string;
  min_confidence: number;
  agreement_ratio: number;
  reason: string;
  confusion_pair_detected?: string | null;
}

export interface UncertaintyAnalysisResult {
  baseline_consensus_plate: string;
  has_uncertainty: boolean;
  uncertain_positions: UncertainPosition[];
  frame_ocr_results: FrameOCRResult[];
}

export interface FeedbackIterationLog {
  iteration: number;
  enhancement_profile: string;
  supporting_frame_indices: number[];
  targeted_positions: number[];
  before_text: string;
  after_text: string;
  resolved_positions: number[];
  remaining_uncertain_positions: number[];
  avg_confidence_before: number;
  avg_confidence_after: number;
  targeted_crop_before_b64?: string | null;
  targeted_crop_after_b64?: string | null;
}

export interface FeedbackLoopResult {
  triggered: boolean;
  iterations_run: number;
  initial_plate: string;
  updated_plate: string;
  resolved_all: boolean;
  logs: FeedbackIterationLog[];
}

export interface VerificationDecision {
  final_plate: string;
  overall_confidence: number;
  format_valid: boolean;
  matched_rule?: string | null;
  status: "VERIFIED" | "NEEDS REVIEW";
  reason: string;
  character_summary: CharacterPrediction[];
  uncertain_positions_final: number[];
}

export interface TrackedPlateResult {
  track_id: number;
  total_frames_detected: number;
  selected_frames_count: number;
  best_supporting_frame_index: number;
  best_supporting_frame_b64: string;
  before_plate_b64: string;
  after_plate_b64: string;
  quality_metrics: FrameQualityMetrics[];
  uncertainty: UncertaintyAnalysisResult;
  feedback_loop: FeedbackLoopResult;
  verification: VerificationDecision;
}

export interface PipelineResponse {
  source_name: string;
  source_type: "video" | "image";
  total_frames_sampled: number;
  resolution: string;
  detector_used: string;
  ocr_engine_used: string;
  processing_time_sec: number;
  tracks: TrackedPlateResult[];
  primary_track_id?: number | null;
}
