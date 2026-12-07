// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

#![forbid(unsafe_code)]

pub mod acoustics;
pub mod basemap;
pub mod cli;
pub mod db;
pub mod export;
pub mod gpu_pipeline;
pub mod ingest;
pub mod map_engine;
pub mod physics;

pub use acoustics::{
    analyze_pulse_cadence, effective_detection_range_m, iso9613_absorption_db_per_m,
    AcousticCadenceAudit,
};
pub use export::{
    evaluate_multi_corridor_lights_out_summary, export_multi_corridor_lights_out_summary,
    format_multi_corridor_lights_out_csv, CorridorLightsOutInterventionRow,
    MultiCorridorLightsOutSummary,
};
pub use physics::{
    breguet_still_air_endurance_and_range, compute_curtailment_pareto_audit,
    compute_flight_energetics_audit, compute_phenology_mismatch_audit,
    drift_compensated_ground_speed_mps, format_curtailment_pareto_csv,
    format_curtailment_pareto_json, format_flight_energetics_csv, format_flight_energetics_json,
    format_phenology_mismatch_csv, format_phenology_mismatch_json, iec_normalized_turbine_power,
    rayleigh_wind_pdf, AltitudeWindProfitRow, CurtailmentParetoReport, CurtailmentSweepPoint,
    FlightEnergeticsReport, GuildPhenologyShift, PhenologyMismatchReport, TaxonFlightBudget,
    TrophicMismatchSeverity,
};
