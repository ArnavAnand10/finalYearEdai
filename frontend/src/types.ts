export interface NetworkNode {
  id: string;
  kind: 'junction' | 'reservoir' | 'tank';
  elevation: number;
  sensor_type: 'pressure' | 'level' | null;
  x: number;
  y: number;
  zone: string;
  nearest_sensor: string;
  is_pressure_sensor: boolean;
  is_unreliable: boolean;
}

export interface NetworkLink {
  id: string;
  node1: string;
  node2: string;
  kind: 'pipe' | 'pump' | 'valve';
  length: number;
  diameter: number;
  is_flow_sensor: boolean;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  mx: number;
  my: number;
  zone: string;
  nearest_sensor: string;
}

export interface ZoneInfo {
  name: string;
  sensors: string[];
  cx: number;
  cy: number;
  hull: [number, number][];
  node_count: number;
  pipe_count: number;
}

export interface NetworkGraph {
  viewBox: { width: number; height: number };
  nodes: NetworkNode[];
  links: NetworkLink[];
  zones: Record<string, ZoneInfo>;
  pressure_sensors: string[];
  flow_sensors: string[];
  level_sensors: string[];
}

export interface ScenarioInfo {
  id: string;
  name: string;
  description: string;
  supports_zone: boolean;
  default_zone: string;
}

export interface SensorReading {
  value: number;
  expected: number;
  residual: number;
  z: number;
  quality: string;
}

export interface IncidentRecord {
  id: number;
  status: 'open' | 'closed';
  confirmed: boolean;
  open_idx: number;
  open_time: string;
  close_time: string | null;
  peak_score: number;
  type: string;
  severity: 'low' | 'medium' | 'high' | 'critical';
  est_flow_m3h: number;
  zone: string;
  reasons: string[];
  acknowledged: boolean;
}

export interface HistoryPoint {
  idx: number;
  time: string;
  xgb_prob: number;
  if_norm: number;
  leak_flow_pred: number;
  net_pressure_res: number;
  inflow: number;
  inflow_expected: number;
}

export interface SimulationState {
  sim_id: string;
  idx: number;
  time: string;
  xgb_prob: number;
  xgb_threshold: number;
  xgb_synth_prob: number;
  if_score: number;
  if_threshold: number;
  if_norm: number;
  leak_flow_pred: number;
  baselines: {
    zscore_pressure: number;
    iqr_robust: number;
    night_flow: number;
  };
  confidence_level: 'Low' | 'Medium' | 'High' | 'Confirmed';
  confidence_score: number;
  alert_active: boolean;
  predicted_zone: string;
  zone_probs: Record<string, number>;
  zone_drops_m: Record<string, number>;
  net_pressure_res: number;
  inflow: number;
  inflow_expected: number;
  pump_flow: number;
  tank_level: number;
  sensors: Record<string, SensorReading>;
  incidents: IncidentRecord[];
  history: HistoryPoint[];
  playback_start: number;
  total_steps: number;
  event_meta: {
    scenario: string;
    target_zone: string;
    event_start_idx: number;
    event_end_idx: number;
    true_magnitude: number;
    target_sensor: string | null;
  };
}
