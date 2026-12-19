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

//! Rayon-parallel mechanistic aeroecology, climate, VIIRS skyglow & radar solver (`src/physics.rs` — v0.6.0):
//! - Global multi-flyway region support (`FlywayRegion`)
//! - Continuous 365-day Day-of-Year (`day_of_year`) astronomical solar declination & photoperiod
//! - CMIP6 downscaled warming (`Cmip6Scenario`), photoperiod-vs-GDD tri-trophic mismatch, and wetland aridity
//! - Megafire smoke plume disruption (`PM2.5 >= 160 ug/m^3` staging halts & 4,000 m over-plume climbs)
//! - VIIRS nighttime skyglow (`UrbanSkyglowDome`) phototactic entrapment, building collisions, and
//!   BirdCast / Audubon `Lights-Out` curfew (`23:00-06:00`) mortality reduction (Van Doren et al. 2021, *PNAS*)
//! - NEXRAD WSR-88D / Aloft OPERA vertical radar profile (`VPTS`) altitude & velocity assimilation.

use crate::basemap::{
    landmarks_for_region, sample_terrain_elevation_m, skyglow_domes_for_region, FlywayRegion,
    LandmarkKind, MilkweedPatch, Taxon, UrbanSkyglowDome, WindTurbine,
};
use crate::db::{spatial_hex_bin, ObservationRecord};
use crate::ingest::{
    build_regional_radar_profiles, regional_synoptic_waypoints, Cmip6Scenario, SynopticNodeWeather,
    VerticalRadarProfile,
};
use crate::map_engine::haversine_km;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeasonPreset {
    SpringNorthbound,
    SummerBreeding,
    AutumnFalloutAndBatPulse,
    OverwinterRoost,
}

impl SeasonPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::SpringNorthbound => "Spring Northbound (DOY 118 / Late Apr)",
            Self::SummerBreeding => "Summer Breeding & Gen 2-3 (DOY 192 / Mid Jul)",
            Self::AutumnFalloutAndBatPulse => "Autumn Fallout & Bat Pulse (DOY 272 / Late Sep)",
            Self::OverwinterRoost => "Overwinter Sanctuary Roost (DOY 345 / Mid Dec)",
        }
    }

    pub fn canonical_doy(self) -> f64 {
        match self {
            Self::SpringNorthbound => 118.0,
            Self::SummerBreeding => 192.0,
            Self::AutumnFalloutAndBatPulse => 272.0,
            Self::OverwinterRoost => 345.0,
        }
    }

    pub fn from_doy(doy: f64) -> Self {
        let d = doy.rem_euclid(365.0);
        if (65.0..162.0).contains(&d) {
            Self::SpringNorthbound
        } else if (162.0..225.0).contains(&d) {
            Self::SummerBreeding
        } else if (225.0..320.0).contains(&d) {
            Self::AutumnFalloutAndBatPulse
        } else {
            Self::OverwinterRoost
        }
    }

    pub fn base_temp_c(self) -> f64 {
        match self {
            Self::SpringNorthbound => 15.5,
            Self::SummerBreeding => 23.5,
            Self::AutumnFalloutAndBatPulse => 14.0,
            Self::OverwinterRoost => 9.5,
        }
    }
}

/// Astronomical solar declination (radians) for continuous Day-of-Year `doy` (`1..=365`).
pub fn solar_declination_rad(doy: f64) -> f64 {
    let axial_tilt_rad = 23.44_f64.to_radians();
    axial_tilt_rad * ((2.0 * PI / 365.0) * (doy - 81.0)).sin()
}

/// Day length (hours of daylight between sunrise and sunset) at `lat_deg` on `doy`.
pub fn photoperiod_hours(lat_deg: f64, doy: f64) -> f64 {
    let phi = lat_deg.clamp(-66.0, 66.0).to_radians();
    let decl = solar_declination_rad(doy);
    let cos_ha = (-phi.tan() * decl.tan()).clamp(-1.0, 1.0);
    (24.0 / PI) * cos_ha.acos()
}

/// Continuous annual migratory target bearing (degrees clockwise from North) driven by DOY and region axis.
pub fn annual_flyway_heading_deg(region: FlywayRegion, doy: f64) -> f64 {
    let d = doy.rem_euclid(365.0);
    let spring_axis = region.spring_axis_bearing_deg();
    let autumn_axis = (spring_axis + 180.0).rem_euclid(360.0);

    if (60.0..165.0).contains(&d) {
        spring_axis
    } else if (165.0..220.0).contains(&d) {
        (spring_axis + 35.0).rem_euclid(360.0)
    } else if (220.0..325.0).contains(&d) {
        autumn_axis
    } else {
        (autumn_axis + 12.0).rem_euclid(360.0)
    }
}

/// Computes tri-trophic phenological mismatch (days) between temperature-cued insect prey (`-3.0 d/C`)
/// and photoperiod-anchored long-distance avian arrival (`-0.4 d/C` + megafire smoke staging lag).
pub fn compute_trophic_mismatch_days(total_delta_t_c: f64, effective_pm25_ugm3: f64) -> f64 {
    let prey_advance_days = -3.0 * total_delta_t_c;
    let smoke_lag_days = if effective_pm25_ugm3 >= 160.0 {
        2.2 + ((effective_pm25_ugm3 - 160.0) / 140.0).clamp(0.0, 1.5) * 2.4
    } else {
        (effective_pm25_ugm3 / 160.0).clamp(0.0, 1.0) * 0.6
    };
    let bird_shift_days = -0.4 * total_delta_t_c + smoke_lag_days;
    bird_shift_days - prey_advance_days
}

/// Returns whether the municipal BirdCast / Audubon `Lights-Out` curfew window (`23:00-06:00`) is active.
pub fn is_lights_out_curfew_active(hour_of_day: f64) -> bool {
    !(6.0..23.0).contains(&hour_of_day)
}

/// Computes the BirdCast / Audubon `Lights-Out` skyglow dimming multiplier (`0.12..=1.0`):
/// - During active curfew (`23:00-06:00`): `1.0 - 0.88 * (lights_out_curfew_pct / 100.0)`
/// - During early dusk/dawn nocturnal shoulder (`06:00-23:00`): `1.0 - 0.32 * (lights_out_curfew_pct / 100.0)`
/// - During daylight (`!is_nocturnal`): `0.0`
pub fn compute_skyglow_curfew_dim(
    hour_of_day: f64,
    is_nocturnal: bool,
    lights_out_curfew_pct: f64,
) -> f64 {
    if !is_nocturnal {
        return 0.0;
    }
    let frac = lights_out_curfew_pct.clamp(0.0, 100.0) / 100.0;
    if is_lights_out_curfew_active(hour_of_day) {
        1.0 - 0.88 * frac
    } else {
        // Early dusk shoulder dimming (35% of peak curfew compliance)
        1.0 - 0.32 * frac
    }
}

/// Computes effective VIIRS urban skyglow radiance (`nW/cm^2/sr`) accounting for nocturnal phase,
/// anthropogenic skyglow multiplier, and `Lights-Out` curfew window dimming (`0..=100%`).
pub fn effective_skyglow_radiance_nw(
    peak_radiance_nw: f64,
    hour_of_day: f64,
    is_nocturnal: bool,
    lights_out_curfew_pct: f64,
    skyglow_mult: f64,
) -> f64 {
    let curfew_dim = compute_skyglow_curfew_dim(hour_of_day, is_nocturnal, lights_out_curfew_pct);
    (peak_radiance_nw * skyglow_mult.clamp(0.0, 3.0) * curfew_dim).max(0.0)
}

/// Continuous-time hourly bat rotor-zone collision hazard rate (`hr^-1`) used by `compute.wgsl`.
pub const BAT_TURBINE_COLLISION_RATE_PER_HR: f64 = 0.16;

/// Continuous-time Poisson step probability `1 - exp(-rate * dt)` invariant under sub-stepping.
pub fn turbine_collision_step_prob(rate_per_hr: f64, dt_hours: f64) -> f64 {
    1.0 - (-rate_per_hr.max(0.0) * dt_hours.max(0.0)).exp()
}

/// Metric `cos(lat)`-scaled longitude half-width (deg) matching a `half_lat_deg` latitude box.
pub fn turbine_box_half_lon_deg(half_lat_deg: f64, lat_deg: f64) -> f64 {
    let cos_lat = lat_deg.to_radians().cos().abs().max(0.2);
    half_lat_deg / cos_lat
}

/// Analytical expectation of nocturnal building-collision mortality avoided (%) for a given
/// `Lights-Out` curtailment percentage (`Van Doren et al. 2021, PNAS`: 50% window darkening yields
/// ~59-64% overall mortality reduction via non-linear phototactic exponent `1.68`).
pub fn compute_lights_out_collision_reduction_pct(lights_out_pct: f64) -> f64 {
    let f_lit = (1.0 - 0.88 * (lights_out_pct.clamp(0.0, 100.0) / 100.0)).clamp(0.08, 1.0);
    (100.0 * (1.0 - f_lit.powf(1.68))).clamp(0.0, 95.0)
}

#[derive(Clone, Debug)]
pub struct SimulationParams {
    pub region: FlywayRegion,
    pub season: SeasonPreset,
    pub day_of_year: f64,
    pub advance_annual_calendar: bool,
    pub cmip6_scenario: Cmip6Scenario,
    pub wind_850_multiplier: f64,
    pub precip_front_mm_hr: f64,
    pub turbine_cut_in_mps: f64,
    pub temp_offset_c: f64,
    pub smoke_pm25_offset_ugm3: f64,
    pub lights_out_curfew_pct: f64,
    pub skyglow_intensity_mult: f64,
    pub radar_nudge_weight: f64,
    pub transect_start: (f64, f64),
    pub transect_end: (f64, f64),
    pub transect_half_width_km: f64,
}

impl Default for SimulationParams {
    fn default() -> Self {
        let region = FlywayRegion::PacificAmericas;
        let season = SeasonPreset::AutumnFalloutAndBatPulse;
        let (ta, tb) = region.default_transect();
        Self {
            region,
            season,
            day_of_year: season.canonical_doy(),
            advance_annual_calendar: true,
            cmip6_scenario: Cmip6Scenario::BaselineHistorical,
            wind_850_multiplier: 1.0,
            precip_front_mm_hr: 0.4,
            turbine_cut_in_mps: 3.5,
            temp_offset_c: 0.0,
            smoke_pm25_offset_ugm3: 0.0,
            lights_out_curfew_pct: 35.0,
            skyglow_intensity_mult: 1.0,
            radar_nudge_weight: 0.65,
            transect_start: ta,
            transect_end: tb,
            transect_half_width_km: 38.0,
        }
    }
}

impl SimulationParams {
    pub fn total_warming_c(&self) -> f64 {
        self.cmip6_scenario.canonical_delta_t_c() + self.temp_offset_c
    }

    pub fn effective_aridity_index(&self, weather_nodes: &[SynopticNodeWeather]) -> f64 {
        let base_aridity = self.cmip6_scenario.canonical_aridity_index();
        if weather_nodes.is_empty() {
            return (base_aridity + (self.temp_offset_c * 0.04)).clamp(0.0, 0.95);
        }
        let mean_sm = weather_nodes
            .iter()
            .map(|n| n.soil_moisture_m3m3)
            .sum::<f64>()
            / (weather_nodes.len() as f64);
        let sm_deficit = ((0.30 - mean_sm) / 0.26).clamp(0.0, 0.85);
        (0.55 * base_aridity + 0.45 * sm_deficit + (self.temp_offset_c * 0.03)).clamp(0.0, 0.95)
    }
}

#[derive(Clone, Debug)]
pub struct FlywayAgent {
    pub id: u32,
    pub taxon: Taxon,
    pub lat: f64,
    pub lon: f64,
    pub alt_agl_m: f64,
    pub vel_u_mps: f64,
    pub vel_v_mps: f64,
    pub energy_reserve: f64,
    pub generation: u8,
    pub gdd_accum: f64,
    pub in_fallout_stopover: bool,
    pub smoke_disrupted: bool,
    pub skyglow_entrained: bool,
    pub is_roosting: bool,
    pub trail: Vec<(f64, f64)>,
}

#[derive(Clone, Debug)]
pub struct TransectPoint {
    pub dist_km: f64,
    pub terrain_m: f64,
    pub alt_agl_m: f64,
    pub taxon: Taxon,
    pub smoke_disrupted: bool,
    pub skyglow_entrained: bool,
}

#[derive(Clone, Debug, Default)]
pub struct TelemetryMetrics {
    pub sim_hours: f64,
    pub hour_of_day: f64,
    pub day_of_year: f64,
    pub photoperiod_hr: f64,
    pub is_nocturnal: bool,
    pub avian_flux_agents_airborne: usize,
    pub fallout_stopover_birds: usize,
    pub smoke_disrupted_birds: usize,
    pub skyglow_entrained_birds: usize,
    pub cumulative_urban_strikes: u32,
    pub baseline_unmitigated_strikes: u32,
    pub avoided_urban_strikes_pct: f64,
    pub active_migrating_bats: usize,
    pub cumulative_bat_rotor_contacts: u32,
    pub baseline_uncurtailed_contacts: u32,
    pub avoided_bat_contacts_pct: f64,
    pub curtailed_energy_pct: f64,
    pub monarch_mean_gdd: f64,
    pub monarch_peak_generation: u8,
    pub monarch_northern_front_lat: f64,
    pub mean_corridor_pm25_ugm3: f64,
    pub trophic_mismatch_days: f64,
    pub trophic_overlap_pct: f64,
    pub wetland_aridity_index: f64,
    pub radar_mtr_birds_km_hr: f64,
    pub radar_peak_alt_m: f64,
    pub enkf_gain: f64,
    pub enkf_rmse: f64,
    pub rmse_history: Vec<f64>,
}

pub struct AeroPhysicsEngine {
    pub agents: Vec<FlywayAgent>,
    pub weather_nodes: Vec<SynopticNodeWeather>,
    pub radar_profiles: Vec<VerticalRadarProfile>,
    pub cached_transect_dem: Option<Vec<(f64, f64)>>,
    pub metrics: TelemetryMetrics,
    enkf_ensemble_gains: Vec<f64>,
    rng_tick: u64,
}

pub const CPU_SWARM_AGENT_COUNT: usize = 480;

/// Computes the multiplier scaling CPU swarm counts (`cpu_agent_count`, normally `480`)
/// or 480-agent hex aggregates to the active GPU swarm size (`gpu_agent_count`).
pub fn compute_gpu_scale_factor(
    gpu_mode_active: bool,
    gpu_agent_count: u32,
    cpu_agent_count: usize,
) -> f64 {
    if gpu_mode_active {
        (gpu_agent_count as f64) / (cpu_agent_count.max(1) as f64)
    } else {
        1.0
    }
}

impl AeroPhysicsEngine {
    pub fn new() -> Self {
        let region = FlywayRegion::PacificAmericas;
        let season = SeasonPreset::AutumnFalloutAndBatPulse;
        let doy = season.canonical_doy();
        let (clat, _, _) = region.default_viewport();
        let weather_nodes = default_synoptic_nodes_for_region(region, Cmip6Scenario::BaselineHistorical);
        let radar_profiles = build_regional_radar_profiles(None, region, &weather_nodes, 0.0);
        let (mean_mtr, peak_alt) = summarize_radar_corridor(&radar_profiles);

        let mut engine = Self {
            agents: Vec::with_capacity(CPU_SWARM_AGENT_COUNT),
            weather_nodes,
            radar_profiles,
            cached_transect_dem: None,
            metrics: TelemetryMetrics {
                sim_hours: 23.25,
                hour_of_day: 23.25,
                day_of_year: doy,
                photoperiod_hr: photoperiod_hours(clat, doy),
                is_nocturnal: true,
                avoided_urban_strikes_pct: compute_lights_out_collision_reduction_pct(35.0),
                trophic_overlap_pct: 100.0,
                radar_mtr_birds_km_hr: mean_mtr,
                radar_peak_alt_m: peak_alt,
                enkf_gain: 1.0,
                enkf_rmse: 0.128,
                ..Default::default()
            },
            enkf_ensemble_gains: (0..48)
                .map(|i| 0.82 + (i as f64 / 47.0) * 0.36)
                .collect(),
            rng_tick: 1,
        };
        engine.reseed_agents(region, season);
        engine
    }

    pub fn reseed_agents(&mut self, region: FlywayRegion, season: SeasonPreset) {
        self.agents.clear();
        let (min_lat, max_lat, min_lon, max_lon) = region.corridor_bounds();
        let lat_span = (max_lat - min_lat).max(2.0);
        let lon_span = (max_lon - min_lon).max(2.0);
        let mid_lon = 0.5 * (min_lon + max_lon);

        let mut id = 0_u32;

        for i in 0..220 {
            let h1 = deterministic_unit(i as u64 * 31 + 7);
            let h2 = deterministic_unit(i as u64 * 67 + 13);
            let h3 = deterministic_unit(i as u64 * 101 + 29);

            let lat_frac = match season {
                SeasonPreset::SpringNorthbound => 0.12 + h1 * 0.62,
                SeasonPreset::OverwinterRoost => 0.08 + h1 * 0.45,
                _ => 0.24 + h1 * 0.68,
            };
            let lat = min_lat + lat_frac * lat_span;
            let lane_offset = if i % 3 != 0 { -0.16 } else { 0.18 };
            let lon = (mid_lon + lane_offset * lon_span + (h2 - 0.5) * 0.36 * lon_span)
                .clamp(min_lon + 0.15, max_lon - 0.15);
            let alt = 480.0 + h3 * 1250.0;

            self.agents.push(FlywayAgent {
                id,
                taxon: Taxon::Bird,
                lat,
                lon,
                alt_agl_m: alt,
                vel_u_mps: 0.0,
                vel_v_mps: 0.0,
                energy_reserve: 0.48 + 0.48 * h2,
                generation: 1,
                gdd_accum: 0.0,
                in_fallout_stopover: false,
                smoke_disrupted: false,
                skyglow_entrained: false,
                is_roosting: false,
                trail: vec![(lat, lon)],
            });
            id += 1;
        }

        for i in 0..140 {
            let h1 = deterministic_unit(i as u64 * 43 + 1009);
            let h2 = deterministic_unit(i as u64 * 89 + 2017);
            let h3 = deterministic_unit(i as u64 * 127 + 3001);

            let lat = min_lat + (0.18 + h1 * 0.72) * lat_span;
            let lon =
                (mid_lon + (h2 - 0.5) * 0.55 * lon_span).clamp(min_lon + 0.15, max_lon - 0.15);

            self.agents.push(FlywayAgent {
                id,
                taxon: Taxon::Bat,
                lat,
                lon,
                alt_agl_m: 55.0 + h3 * 240.0,
                vel_u_mps: 0.0,
                vel_v_mps: 0.0,
                energy_reserve: 0.6 + 0.35 * h1,
                generation: 1,
                gdd_accum: 0.0,
                in_fallout_stopover: false,
                smoke_disrupted: false,
                skyglow_entrained: false,
                is_roosting: false,
                trail: vec![(lat, lon)],
            });
            id += 1;
        }

        for i in 0..120 {
            let h1 = deterministic_unit(i as u64 * 53 + 5003);
            let h2 = deterministic_unit(i as u64 * 97 + 6011);
            let h3 = deterministic_unit(i as u64 * 139 + 7027);

            let (lat_frac, gen, gdd) = match season {
                SeasonPreset::OverwinterRoost => (0.06 + h1 * 0.28, 4, 310.0 + h3 * 40.0),
                SeasonPreset::SpringNorthbound => (0.14 + h1 * 0.45, 1, 140.0 + h3 * 190.0),
                _ => (0.28 + h1 * 0.52, 3, 210.0 + h3 * 135.0),
            };
            let lat = min_lat + lat_frac * lat_span;
            let lon =
                (mid_lon + (h2 - 0.5) * 0.48 * lon_span).clamp(min_lon + 0.15, max_lon - 0.15);

            self.agents.push(FlywayAgent {
                id,
                taxon: Taxon::Butterfly,
                lat,
                lon,
                alt_agl_m: 12.0 + h3 * 95.0,
                vel_u_mps: 0.0,
                vel_v_mps: 0.0,
                energy_reserve: 0.7,
                generation: gen,
                gdd_accum: gdd,
                in_fallout_stopover: false,
                smoke_disrupted: false,
                skyglow_entrained: false,
                is_roosting: false,
                trail: vec![(lat, lon)],
            });
            id += 1;
        }
        debug_assert_eq!(self.agents.len(), CPU_SWARM_AGENT_COUNT);
    }

    /// Advances the multi-taxa IBM forward by `dt_hours` in parallel via Rayon and updates metrics.
    pub fn step(
        &mut self,
        dt_hours: f64,
        params: &SimulationParams,
        turbines: &[WindTurbine],
        milkweed: &[MilkweedPatch],
        observations: &[ObservationRecord],
    ) {
        self.rng_tick = self.rng_tick.wrapping_add(1);
        self.metrics.sim_hours += dt_hours;
        self.metrics.hour_of_day = self.metrics.sim_hours.rem_euclid(24.0);

        let active_doy = if params.advance_annual_calendar {
            (params.day_of_year + self.metrics.sim_hours / 24.0 - 1.0).rem_euclid(365.0) + 1.0
        } else {
            params.day_of_year.clamp(1.0, 365.0)
        };
        self.metrics.day_of_year = active_doy;

        let (center_lat, _, _) = params.region.default_viewport();
        let day_len_hr = photoperiod_hours(center_lat, active_doy);
        self.metrics.photoperiod_hr = day_len_hr;

        let sunrise_hr = (12.0 - 0.5 * day_len_hr).clamp(3.5, 9.5);
        let sunset_hr = (12.0 + 0.5 * day_len_hr).clamp(15.0, 21.5);
        let hr = self.metrics.hour_of_day;
        let is_nocturnal = hr < sunrise_hr || hr > sunset_hr;
        let is_dusk_window = hr >= (sunset_hr - 1.2) && hr <= (sunset_hr + 4.2).min(23.9);
        self.metrics.is_nocturnal = is_nocturnal;

        let mean_node_pm25 = if self.weather_nodes.is_empty() {
            10.0
        } else {
            self.weather_nodes.iter().map(|n| n.pm25_ugm3).sum::<f64>()
                / (self.weather_nodes.len() as f64)
        };
        let eff_corridor_pm25 = (mean_node_pm25 + params.smoke_pm25_offset_ugm3).max(0.0);
        self.metrics.mean_corridor_pm25_ugm3 = eff_corridor_pm25;

        let total_dt = params.total_warming_c();
        let mismatch_days = compute_trophic_mismatch_days(total_dt, eff_corridor_pm25);
        let trophic_overlap = (-0.5 * (mismatch_days / 11.5).powi(2)).exp().clamp(0.08, 1.0);
        let aridity = params.effective_aridity_index(&self.weather_nodes);

        self.metrics.trophic_mismatch_days = mismatch_days;
        self.metrics.trophic_overlap_pct = trophic_overlap * 100.0;
        self.metrics.wetland_aridity_index = aridity;

        let (mean_mtr, radar_peak_alt_asl) = summarize_radar_corridor(&self.radar_profiles);
        self.metrics.radar_mtr_birds_km_hr = mean_mtr;
        self.metrics.radar_peak_alt_m = radar_peak_alt_asl;

        let refueling_mult = trophic_overlap * (1.0 - 0.55 * aridity).clamp(0.25, 1.0);
        let enkf_gain = self.metrics.enkf_gain;
        let weather_snapshot = self.weather_nodes.clone();
        let skyglow_domes = skyglow_domes_for_region(params.region);
        let tick_seed = self.rng_tick;
        let heading_rad = annual_flyway_heading_deg(params.region, active_doy).to_radians();
        let target_u = heading_rad.sin();
        let target_v = heading_rad.cos();

        let refuges: Vec<(f64, f64)> = landmarks_for_region(params.region)
            .iter()
            .filter(|l| {
                l.kind == LandmarkKind::WildlifeRefuge || l.kind == LandmarkKind::MonarchSanctuary
            })
            .map(|l| (l.lat, l.lon))
            .collect();

        let (min_lat, max_lat, min_lon, max_lon) = params.region.corridor_bounds();
        let mid_lon = 0.5 * (min_lon + max_lon);
        let radar_nudge = params.radar_nudge_weight.clamp(0.0, 1.0);
        let _ = is_dusk_window;

        let contact_flags: Vec<(u32, u32, u32, u32)> = self
            .agents
            .par_iter_mut()
            .map(|agent| {
                let jitter_a = deterministic_unit(
                    (agent.id as u64)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(tick_seed),
                ) - 0.5;
                let jitter_b = deterministic_unit(
                    (agent.id as u64)
                        .wrapping_mul(1442695040888963407)
                        .wrapping_add(tick_seed * 7),
                ) - 0.5;

                let phase_hr = (deterministic_unit(
                    (agent.id as u64)
                        .wrapping_mul(747796405)
                        .wrapping_add(2891336453),
                ) - 0.5)
                    * 2.2;
                let halo_deg = 0.18
                    + 0.27
                        * deterministic_unit(
                            (agent.id as u64)
                                .wrapping_mul(277803737)
                                .wrapping_add(1442695041),
                        );
                let halo_spin = if agent.id % 2 == 0 { 1.0 } else { -1.0 };
                let local_hr = (hr + (agent.lon - mid_lon) / 15.0 + phase_hr).rem_euclid(24.0);
                let nocturnal_drive = if local_hr > 12.0 {
                    smoothstep_f64(sunset_hr - 1.25, sunset_hr + 0.95, local_hr)
                } else {
                    1.0 - smoothstep_f64(sunrise_hr - 0.95, sunrise_hr + 1.25, local_hr)
                };
                let dusk_pulse = smoothstep_f64(sunset_hr - 1.5, sunset_hr, local_hr)
                    * (1.0 - smoothstep_f64(sunset_hr + 0.5, sunset_hr + 3.0, local_hr));
                let diurnal_drive = 1.0 - nocturnal_drive;
                let bat_drive = (nocturnal_drive + 0.55 * dusk_pulse).clamp(0.0, 1.0);

                let (temp_2m, precip_local, pm25_local, u80, v80, ws80, u850, v850) =
                    interpolate_weather(&weather_snapshot, agent.lat, agent.lon, params, active_doy);

                let mut actual_bat_contact = 0_u32;
                let mut baseline_bat_contact = 0_u32;
                let mut actual_urban_strike = 0_u32;
                let mut baseline_urban_strike = 0_u32;

                match agent.taxon {
                    Taxon::Bird => {
                        let total_precip = precip_local + params.precip_front_mm_hr;
                        let severe_smoke = pm25_local >= 160.0;
                        agent.smoke_disrupted = severe_smoke;
                        agent.skyglow_entrained = false;

                        let smoke_halt = severe_smoke && (agent.id % 5 < 2);
                        let is_diurnal_bird = (agent.id % 20) >= 13;
                        let circadian_drive = if is_diurnal_bird {
                            diurnal_drive
                        } else {
                            nocturnal_drive
                        };

                        if circadian_drive > 0.25 && total_precip < 2.2 && !smoke_halt && agent.energy_reserve > 0.12 {
                            agent.in_fallout_stopover = false;
                            agent.is_roosting = false;
                            let smoke_drag = if severe_smoke { 0.78 } else { 1.0 };
                            let speed_ramp = 0.48 + 0.52 * circadian_drive;
                            let airspeed = 11.5 * enkf_gain * smoke_drag * speed_ramp;
                            let lateral_disp = if severe_smoke { 4.8 } else { 2.2 };

                            // Check VIIRS urban skyglow phototactic pull & building collision risk
                            let (glow_u, glow_v, eff_rad_nw, base_rad_nw, hazard_idx) = if !is_diurnal_bird {
                                sample_skyglow_pull(
                                    agent.lat,
                                    agent.lon,
                                    &skyglow_domes,
                                    local_hr,
                                    nocturnal_drive > 0.35,
                                    params.lights_out_curfew_pct,
                                    params.skyglow_intensity_mult,
                                )
                            } else {
                                (0.0, 0.0, 0.0, 0.0, 0.0)
                            };

                            if eff_rad_nw > 14.0 && !severe_smoke {
                                agent.skyglow_entrained = true;
                                let pull_strength = (eff_rad_nw / 110.0).clamp(0.12, 0.88);
                                let orbit_u = -glow_v * halo_spin;
                                let orbit_v = glow_u * halo_spin;
                                agent.vel_u_mps = airspeed
                                    * ((1.0 - 0.55 * pull_strength) * target_u
                                        + 0.45 * pull_strength * glow_u
                                        + 0.42 * pull_strength * orbit_u)
                                    + 0.7 * u850
                                    + jitter_a * 4.2;
                                agent.vel_v_mps = airspeed
                                    * ((1.0 - 0.55 * pull_strength) * target_v
                                        + 0.45 * pull_strength * glow_v
                                        + 0.42 * pull_strength * orbit_v)
                                    + 0.7 * v850
                                    + jitter_b * 4.2;
                                // Skyglow disorientation draws nocturnal songbirds down into <260 m AGL facade zone
                                let target_canopy_agl = 85.0 + 115.0 * (1.0 - pull_strength);
                                agent.alt_agl_m = (0.68 * agent.alt_agl_m + 0.32 * target_canopy_agl + jitter_a * 24.0)
                                    .clamp(28.0, 320.0);
                                agent.energy_reserve = (agent.energy_reserve - 0.025 * dt_hours).max(0.04);

                                // Van Doren et al. (2021, PNAS): windy nocturnal migration + lit windows -> glass collisions
                                let wind_amp = (1.0 + 0.035 * u850.hypot(v850)).clamp(1.0, 1.6);
                                let base_prob = 0.095 * hazard_idx * (base_rad_nw / 100.0).powf(1.68) * wind_amp * dt_hours.min(1.5);
                                let eff_prob = 0.095 * hazard_idx * (eff_rad_nw / 100.0).powf(1.68) * wind_amp * dt_hours.min(1.5);
                                let roll = deterministic_unit((agent.id as u64).wrapping_mul(2654435761) ^ tick_seed);
                                if roll < base_prob {
                                    baseline_urban_strike = 1;
                                }
                                if roll < eff_prob {
                                    actual_urban_strike = 1;
                                }
                            } else {
                                agent.vel_u_mps = airspeed * target_u + u850 + jitter_a * lateral_disp;
                                agent.vel_v_mps = airspeed * target_v + v850 + jitter_b * lateral_disp;
                                if severe_smoke {
                                    agent.alt_agl_m = (agent.alt_agl_m + 240.0 * dt_hours.max(0.2) + jitter_a * 65.0)
                                        .clamp(1850.0, 3850.0);
                                } else {
                                    let ground_m = sample_terrain_elevation_m(agent.lat, agent.lon);
                                    let radar_target_agl = (radar_peak_alt_asl - ground_m).clamp(480.0, 3200.0);
                                    let free_agl = (agent.alt_agl_m + jitter_a * 65.0).clamp(520.0, 3400.0);
                                    agent.alt_agl_m = (1.0 - 0.22 * radar_nudge) * free_agl
                                        + (0.22 * radar_nudge) * radar_target_agl;
                                }
                                let burn_rate = if severe_smoke { 0.026 } else { 0.018 };
                                agent.energy_reserve = (agent.energy_reserve - burn_rate * dt_hours).max(0.04);
                            }
                        } else {
                            agent.in_fallout_stopover = total_precip >= 2.2 || smoke_halt;
                            agent.is_roosting = true;
                            let (pull_u, pull_v) =
                                halo_attractor_vec(agent.lat, agent.lon, &refuges, halo_deg, halo_spin);
                            agent.vel_u_mps = pull_u * 2.2 + 0.35 * target_u + jitter_a * 0.85;
                            agent.vel_v_mps = pull_v * 2.2 + 0.35 * target_v + jitter_b * 0.85;
                            agent.alt_agl_m = (agent.alt_agl_m * 0.72).clamp(15.0, 140.0);
                            agent.energy_reserve =
                                (agent.energy_reserve + 0.048 * refueling_mult * dt_hours).min(1.0);
                        }
                    }
                    Taxon::Bat => {
                        agent.smoke_disrupted = pm25_local >= 160.0;
                        agent.skyglow_entrained = false;
                        let warm_enough = temp_2m > 7.5;
                        let low_wind_pulse = ws80 < 6.8;
                        let smoke_suppression = if pm25_local >= 160.0 { 0.62 } else { 1.0 };
                        if bat_drive > 0.22 && warm_enough {
                            agent.is_roosting = false;
                            let pulse_boost = (if low_wind_pulse { 1.35 } else { 0.55 }) * (0.45 + 0.55 * bat_drive);
                            let airspeed = 6.8 * pulse_boost * smoke_suppression * enkf_gain;
                            agent.vel_u_mps = airspeed * target_u + 0.45 * u80 + jitter_a * 1.8;
                            agent.vel_v_mps = airspeed * target_v + 0.45 * v80 + jitter_b * 1.8;
                            agent.alt_agl_m = (agent.alt_agl_m + jitter_b * 28.0).clamp(40.0, 300.0);

                            for t in turbines {
                                let cos_t_lat = t.lat.to_radians().cos().abs().max(0.2);
                                if (agent.lat - t.lat).abs() < 0.045
                                    && (agent.lon - t.lon).abs() * cos_t_lat < 0.045
                                {
                                    let r_rad = t.rotor_diameter_m * 0.5;
                                    let z_min = (t.hub_height_m - r_rad).max(15.0);
                                    let z_max = t.hub_height_m + r_rad;
                                    if agent.alt_agl_m >= z_min && agent.alt_agl_m <= z_max {
                                        if ws80 >= 3.0 && ws80 <= 25.0 {
                                            baseline_bat_contact = 1;
                                        }
                                        if ws80 >= params.turbine_cut_in_mps && ws80 <= 25.0 {
                                            actual_bat_contact = 1;
                                        }
                                        break;
                                    }
                                }
                            }
                        } else {
                            agent.is_roosting = true;
                            agent.vel_u_mps = 0.45 * target_u + jitter_a * 0.65;
                            agent.vel_v_mps = 0.45 * target_v + jitter_b * 0.65;
                            agent.alt_agl_m = (agent.alt_agl_m * 0.65).clamp(12.0, 42.0);
                        }
                    }
                    Taxon::Butterfly => {
                        agent.smoke_disrupted = pm25_local >= 160.0;
                        agent.skyglow_entrained = false;
                        let gdd_rate_per_hr = (temp_2m - 11.5).max(0.0) / 24.0;
                        agent.gdd_accum += gdd_rate_per_hr * dt_hours;
                        if agent.gdd_accum >= 352.0 {
                            agent.gdd_accum -= 352.0;
                            agent.generation = (agent.generation % 4) + 1;
                        }

                        let (mw_u, mw_v) = nearest_milkweed_halo_vec(
                            agent.lat,
                            agent.lon,
                            milkweed,
                            aridity,
                            halo_deg,
                            halo_spin,
                        );
                        if diurnal_drive > 0.22 && (12.5..=35.5).contains(&temp_2m) && pm25_local < 220.0 {
                            agent.is_roosting = false;
                            let airspeed = 4.2 * enkf_gain * (0.42 + 0.58 * diurnal_drive);
                            agent.vel_u_mps = airspeed * (0.68 * target_u + 0.32 * mw_u)
                                + 0.30 * u80
                                + jitter_a * 1.4;
                            agent.vel_v_mps = airspeed * (0.68 * target_v + 0.32 * mw_v)
                                + 0.30 * v80
                                + jitter_b * 1.4;
                            agent.alt_agl_m =
                                (14.0 + (temp_2m - 12.0) * 4.2 + jitter_a * 16.0).clamp(5.0, 120.0);
                        } else {
                            agent.is_roosting = true;
                            agent.vel_u_mps = 0.85 * mw_u + 0.45 * target_u + jitter_a * 0.45;
                            agent.vel_v_mps = 0.85 * mw_v + 0.45 * target_v + jitter_b * 0.45;
                            agent.alt_agl_m = 5.0;
                        }
                    }
                }

                let dt_sec = dt_hours * 3600.0;
                let dlat = (agent.vel_v_mps * dt_sec) / 111_320.0;
                let cos_lat = agent.lat.to_radians().cos().abs().max(0.2);
                let dlon = (agent.vel_u_mps * dt_sec) / (111_320.0 * cos_lat);

                let mut next_lat = agent.lat + dlat;
                if next_lat < min_lat {
                    next_lat = max_lat - 0.6;
                    agent.trail.clear();
                } else if next_lat > max_lat {
                    next_lat = min_lat + 0.6;
                    agent.trail.clear();
                }
                agent.lat = next_lat;
                agent.lon = (agent.lon + dlon).clamp(min_lon, max_lon);

                if tick_seed % 2 == 0 {
                    agent.trail.push((agent.lat, agent.lon));
                    if agent.trail.len() > 14 {
                        agent.trail.remove(0);
                    }
                }

                (
                    actual_bat_contact,
                    baseline_bat_contact,
                    actual_urban_strike,
                    baseline_urban_strike,
                )
            })
            .collect();

        let step_bat_actual: u32 = contact_flags.iter().map(|c| c.0).sum();
        let step_bat_base: u32 = contact_flags.iter().map(|c| c.1).sum();
        let step_urb_actual: u32 = contact_flags.iter().map(|c| c.2).sum();
        let step_urb_base: u32 = contact_flags.iter().map(|c| c.3).sum();

        self.metrics.cumulative_bat_rotor_contacts = self
            .metrics
            .cumulative_bat_rotor_contacts
            .saturating_add(step_bat_actual);
        self.metrics.baseline_uncurtailed_contacts = self
            .metrics
            .baseline_uncurtailed_contacts
            .saturating_add(step_bat_base);

        self.metrics.cumulative_urban_strikes = self
            .metrics
            .cumulative_urban_strikes
            .saturating_add(step_urb_actual);
        self.metrics.baseline_unmitigated_strikes = self
            .metrics
            .baseline_unmitigated_strikes
            .saturating_add(step_urb_base);

        if self.metrics.baseline_uncurtailed_contacts > 0 {
            let saved = self
                .metrics
                .baseline_uncurtailed_contacts
                .saturating_sub(self.metrics.cumulative_bat_rotor_contacts) as f64;
            self.metrics.avoided_bat_contacts_pct =
                (100.0 * saved / self.metrics.baseline_uncurtailed_contacts as f64).clamp(0.0, 100.0);
        } else {
            let cut_delta = (params.turbine_cut_in_mps - 3.0).max(0.0);
            self.metrics.avoided_bat_contacts_pct = (1.0 - (-0.52 * cut_delta).exp()) * 88.0;
        }

        if self.metrics.baseline_unmitigated_strikes > 8 {
            let saved_urb = self
                .metrics
                .baseline_unmitigated_strikes
                .saturating_sub(self.metrics.cumulative_urban_strikes) as f64;
            self.metrics.avoided_urban_strikes_pct =
                (100.0 * saved_urb / self.metrics.baseline_unmitigated_strikes as f64)
                    .clamp(0.0, 100.0);
        } else {
            self.metrics.avoided_urban_strikes_pct =
                compute_lights_out_collision_reduction_pct(params.lights_out_curfew_pct);
        }

        let cut_excess = (params.turbine_cut_in_mps - 3.0).max(0.0);
        self.metrics.curtailed_energy_pct = (0.42 * cut_excess.powf(2.15)).clamp(0.0, 18.5);

        let mut birds_airborne = 0usize;
        let mut birds_fallout = 0usize;
        let mut birds_smoke = 0usize;
        let mut birds_skyglow = 0usize;
        let mut bats_active = 0usize;
        let mut gdd_sum = 0.0_f64;
        let mut bfly_count = 0usize;
        let mut max_gen = 1_u8;
        let mut north_lat = min_lat;

        for a in &self.agents {
            match a.taxon {
                Taxon::Bird => {
                    if a.alt_agl_m > 160.0 || a.skyglow_entrained {
                        birds_airborne += 1;
                    }
                    if a.in_fallout_stopover {
                        birds_fallout += 1;
                    }
                    if a.smoke_disrupted {
                        birds_smoke += 1;
                    }
                    if a.skyglow_entrained {
                        birds_skyglow += 1;
                    }
                }
                Taxon::Bat => {
                    if a.alt_agl_m > 36.0 {
                        bats_active += 1;
                    }
                }
                Taxon::Butterfly => {
                    gdd_sum += a.gdd_accum;
                    bfly_count += 1;
                    max_gen = max_gen.max(a.generation);
                    north_lat = north_lat.max(a.lat);
                }
            }
        }

        self.metrics.avian_flux_agents_airborne = birds_airborne;
        self.metrics.fallout_stopover_birds = birds_fallout;
        self.metrics.smoke_disrupted_birds = birds_smoke;
        self.metrics.skyglow_entrained_birds = birds_skyglow;
        self.metrics.active_migrating_bats = bats_active;
        self.metrics.monarch_mean_gdd = if bfly_count > 0 {
            gdd_sum / bfly_count as f64
        } else {
            0.0
        };
        self.metrics.monarch_peak_generation = max_gen;
        self.metrics.monarch_northern_front_lat = north_lat;

        if self.rng_tick % 4 == 0 {
            self.assimilate_enkf(observations, radar_nudge);
        }
    }

    fn assimilate_enkf(&mut self, observations: &[ObservationRecord], radar_nudge: f64) {
        if observations.is_empty() {
            return;
        }
        let mut obs_bins: HashMap<String, f64> = HashMap::new();
        for o in observations {
            *obs_bins.entry(o.hex_bin.clone()).or_insert(0.0) += (o.count as f64).ln_1p() + 1.0;
        }
        let obs_norm: f64 = obs_bins.values().sum::<f64>().max(1.0);

        let mut sim_bins: HashMap<String, f64> = HashMap::new();
        for a in &self.agents {
            let b = spatial_hex_bin(a.lat, a.lon);
            *sim_bins.entry(b).or_insert(0.0) += 1.0;
        }
        let sim_norm: f64 = sim_bins.values().sum::<f64>().max(1.0);

        let mut sq_err = 0.0_f64;
        let mut n = 0usize;
        for (bin, obs_val) in &obs_bins {
            let y_obs = obs_val / obs_norm;
            let y_sim = sim_bins.get(bin).copied().unwrap_or(0.0) / sim_norm;
            let diff = y_obs - y_sim;
            sq_err += diff * diff;
            n += 1;
        }
        let raw_rmse = if n > 0 { (sq_err / n as f64).sqrt() } else { 0.1 };
        // Vertical radar profile (`VPTS`) constraint reduces altitude-velocity state uncertainty
        let rmse = (raw_rmse * (1.0 - 0.18 * radar_nudge)).max(0.025);

        let mean_g =
            self.enkf_ensemble_gains.iter().sum::<f64>() / (self.enkf_ensemble_gains.len() as f64);
        let var_g = self
            .enkf_ensemble_gains
            .iter()
            .map(|g| (g - mean_g).powi(2))
            .sum::<f64>()
            / (self.enkf_ensemble_gains.len() as f64);
        let obs_var = 0.025_f64 * (1.0 - 0.25 * radar_nudge).max(0.5);
        let kalman_k = var_g / (var_g + obs_var);
        let innovation = (0.12 - rmse).clamp(-0.08, 0.08);

        for (idx, g) in self.enkf_ensemble_gains.iter_mut().enumerate() {
            let pert = (deterministic_unit(self.rng_tick * 97 + idx as u64) - 0.5) * 0.012;
            *g = (*g + kalman_k * innovation + pert).clamp(0.65, 1.45);
        }

        self.metrics.enkf_gain =
            self.enkf_ensemble_gains.iter().sum::<f64>() / (self.enkf_ensemble_gains.len() as f64);
        self.metrics.enkf_rmse = rmse;
        self.metrics.rmse_history.push(rmse);
        if self.metrics.rmse_history.len() > 120 {
            self.metrics.rmse_history.remove(0);
        }
    }

    /// Samples terrain profile (`(dist_km, terrain_m)`) using cached Copernicus GLO-90 `/v1/elevation`
    /// points when available or multi-continent offline DEM fallback otherwise.
    pub fn compute_transect_slice(
        &self,
        params: &SimulationParams,
    ) -> (f64, Vec<(f64, f64)>, Vec<TransectPoint>) {
        let (lat_a, lon_a) = params.transect_start;
        let (lat_b, lon_b) = params.transect_end;
        let total_km = haversine_km(lat_a, lon_a, lat_b, lon_b).max(1.0);

        let elev_at_frac = |t: f64| -> f64 {
            if let Some(dem) = &self.cached_transect_dem {
                if dem.len() >= 2 {
                    let pos = (t.clamp(0.0, 1.0)) * ((dem.len() - 1) as f64);
                    let idx0 = (pos.floor() as usize).min(dem.len() - 1);
                    let idx1 = (idx0 + 1).min(dem.len() - 1);
                    let frac = pos - (idx0 as f64);
                    return dem[idx0].1 * (1.0 - frac) + dem[idx1].1 * frac;
                }
            }
            let lat = lat_a + (lat_b - lat_a) * t;
            let lon = lon_a + (lon_b - lon_a) * t;
            sample_terrain_elevation_m(lat, lon)
        };

        let steps = 72usize;
        let mut terrain_profile = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            terrain_profile.push((t * total_km, elev_at_frac(t)));
        }

        let dlat = lat_b - lat_a;
        let dlon = lon_b - lon_a;
        let seg_len_sq = (dlat * dlat + dlon * dlon).max(1e-9);

        let mut projected = Vec::new();
        for a in &self.agents {
            let t = (((a.lat - lat_a) * dlat + (a.lon - lon_a) * dlon) / seg_len_sq).clamp(0.0, 1.0);
            let proj_lat = lat_a + t * dlat;
            let proj_lon = lon_a + t * dlon;
            let cross_km = haversine_km(a.lat, a.lon, proj_lat, proj_lon);
            if cross_km <= params.transect_half_width_km {
                projected.push(TransectPoint {
                    dist_km: t * total_km,
                    terrain_m: elev_at_frac(t),
                    alt_agl_m: a.alt_agl_m,
                    taxon: a.taxon,
                    smoke_disrupted: a.smoke_disrupted,
                    skyglow_entrained: a.skyglow_entrained,
                });
            }
        }

        (total_km, terrain_profile, projected)
    }

    pub fn hex_density_counts(&self) -> HashMap<String, usize> {
        let mut counts = HashMap::new();
        for a in &self.agents {
            *counts.entry(spatial_hex_bin(a.lat, a.lon)).or_insert(0) += 1;
        }
        counts
    }
}

pub fn summarize_radar_corridor(profiles: &[VerticalRadarProfile]) -> (f64, f64) {
    if profiles.is_empty() {
        return (1850.0, 980.0);
    }
    let n = profiles.len() as f64;
    let mtr = profiles.iter().map(|p| p.mtr_birds_km_hr).sum::<f64>() / n;
    let peak = profiles.iter().map(|p| p.peak_altitude_m_asl).sum::<f64>() / n;
    (mtr, peak)
}

fn sample_skyglow_pull(
    lat: f64,
    lon: f64,
    domes: &[UrbanSkyglowDome],
    hour_of_day: f64,
    is_nocturnal: bool,
    lights_out_pct: f64,
    skyglow_mult: f64,
) -> (f64, f64, f64, f64, f64) {
    if !is_nocturnal || domes.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut best_eff = 0.0_f64;
    let mut best_base = 0.0_f64;
    let mut best_u = 0.0_f64;
    let mut best_v = 0.0_f64;
    let mut best_haz = 0.0_f64;

    for dome in domes {
        let dist_km = haversine_km(lat, lon, dome.lat, dome.lon);
        let reach_km = dome.radius_km * 1.85;
        if dist_km <= reach_km {
            let decay = (-0.5 * (dist_km / dome.radius_km.max(8.0)).powi(2)).exp();
            let base_rad = dome.peak_radiance_nw_cm2_sr * skyglow_mult.clamp(0.0, 3.0) * decay;
            let eff_rad = effective_skyglow_radiance_nw(
                dome.peak_radiance_nw_cm2_sr,
                hour_of_day,
                is_nocturnal,
                lights_out_pct,
                skyglow_mult,
            ) * decay;
            if eff_rad > best_eff {
                best_eff = eff_rad;
                best_base = base_rad;
                best_haz = dome.glass_hazard_index;
                let dlat = dome.lat - lat;
                let dlon = dome.lon - lon;
                let len = (dlat * dlat + dlon * dlon).sqrt().max(1e-5);
                best_u = dlon / len;
                best_v = dlat / len;
            }
        }
    }
    (best_u, best_v, best_eff, best_base, best_haz)
}

fn interpolate_weather(
    nodes: &[SynopticNodeWeather],
    lat: f64,
    lon: f64,
    params: &SimulationParams,
    doy: f64,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let seasonal_mod_c = 6.5 * ((2.0 * PI / 365.0) * (doy - 110.0)).sin();
    let total_warming = params.total_warming_c();

    if nodes.is_empty() {
        let base_t = 15.0 + seasonal_mod_c + total_warming;
        return (
            base_t,
            0.0,
            (10.0 + params.smoke_pm25_offset_ugm3).max(0.0),
            1.2,
            -3.5,
            3.7,
            2.5,
            -7.5,
        );
    }

    let mut w_sum = 0.0;
    let mut temp = 0.0;
    let mut precip = 0.0;
    let mut pm25 = 0.0;
    let mut u80 = 0.0;
    let mut v80 = 0.0;
    let mut u850 = 0.0;
    let mut v850 = 0.0;

    for n in nodes {
        let d2 = ((lat - n.lat).powi(2) + (lon - n.lon).powi(2)).max(0.02);
        let w = 1.0 / d2;
        w_sum += w;
        temp += w * n.temp_2m_c;
        precip += w * n.precip_mm_hr;
        pm25 += w * n.pm25_ugm3;

        let r80 = (n.wind_80m_deg + 180.0).to_radians();
        u80 += w * n.wind_80m_mps * r80.sin();
        v80 += w * n.wind_80m_mps * r80.cos();

        let r850 = (n.wind_850_deg + 180.0).to_radians();
        u850 += w * n.wind_850_mps * r850.sin();
        v850 += w * n.wind_850_mps * r850.cos();
    }

    let inv = 1.0 / w_sum.max(1e-9);
    let t_final = temp * inv + 0.35 * seasonal_mod_c + total_warming;
    let p_final = precip * inv;
    let pm_final = (pm25 * inv + params.smoke_pm25_offset_ugm3).max(0.0);
    let u80_f = u80 * inv;
    let v80_f = v80 * inv;
    let ws80_f = (u80_f * u80_f + v80_f * v80_f).sqrt();
    let u850_f = u850 * inv * params.wind_850_multiplier;
    let v850_f = v850 * inv * params.wind_850_multiplier;

    (t_final, p_final, pm_final, u80_f, v80_f, ws80_f, u850_f, v850_f)
}

#[inline]
fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn halo_steer(dlat: f64, dlon: f64, halo_deg: f64, spin: f64) -> (f64, f64) {
    let dist = dlon.hypot(dlat).max(1e-5);
    let ru = dlon / dist;
    let rv = dlat / dist;
    let tu = -rv * spin;
    let tv = ru * spin;
    let radial_push = if dist > halo_deg {
        ((dist - halo_deg) / halo_deg).clamp(0.0, 1.0)
    } else {
        -((halo_deg - dist) / halo_deg).clamp(0.0, 0.72)
    };
    let tan_w = 0.85 * (1.0 - (dist / (halo_deg * 2.4)).clamp(0.0, 1.0)) + 0.15;
    let vx = radial_push * ru + tan_w * tu;
    let vy = radial_push * rv + tan_w * tv;
    let norm = vx.hypot(vy).max(1e-5);
    (vx / norm, vy / norm)
}

fn halo_attractor_vec(
    lat: f64,
    lon: f64,
    targets: &[(f64, f64)],
    halo_deg: f64,
    spin: f64,
) -> (f64, f64) {
    let mut best_d2 = f64::MAX;
    let mut best = (0.0, 0.0);
    for &(tlat, tlon) in targets {
        let dlat = tlat - lat;
        let dlon = tlon - lon;
        let d2 = dlat * dlat + dlon * dlon;
        if d2 < best_d2 {
            best_d2 = d2;
            best = halo_steer(dlat, dlon, halo_deg, spin);
        }
    }
    best
}

fn nearest_milkweed_halo_vec(
    lat: f64,
    lon: f64,
    patches: &[MilkweedPatch],
    aridity_index: f64,
    halo_deg: f64,
    spin: f64,
) -> (f64, f64) {
    let mut best_score = f64::MAX;
    let mut best = (0.0, 0.0);
    let drought_scale = (1.0 - 0.55 * aridity_index).clamp(0.25, 1.0);
    for p in patches {
        let dlat = p.lat - lat;
        let dlon = p.lon - lon;
        let d2 = (dlat * dlat + dlon * dlon).max(1e-6);
        let eff_area = (p.area_ha * drought_scale).max(1.0);
        let weighted = d2 / eff_area.sqrt();
        if weighted < best_score {
            best_score = weighted;
            best = halo_steer(dlat, dlon, halo_deg, spin);
        }
    }
    best
}

fn deterministic_unit(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / ((1_u64 << 53) as f64)
}

pub fn default_synoptic_nodes() -> Vec<SynopticNodeWeather> {
    default_synoptic_nodes_for_region(FlywayRegion::PacificAmericas, Cmip6Scenario::BaselineHistorical)
}

pub fn default_synoptic_nodes_for_region(
    region: FlywayRegion,
    ssp: Cmip6Scenario,
) -> Vec<SynopticNodeWeather> {
    let waypoints = regional_synoptic_waypoints(region);
    let sm = (0.28 * (1.0 - 0.55 * ssp.canonical_aridity_index())).clamp(0.04, 0.45);
    let base_pm = match ssp {
        Cmip6Scenario::Ssp585High => 42.0,
        Cmip6Scenario::Ssp370Regional => 26.0,
        _ => 11.5,
    };

    waypoints
        .into_iter()
        .enumerate()
        .map(|(idx, (name, lat, lon))| SynopticNodeWeather {
            name: name.to_string(),
            lat,
            lon,
            temp_2m_c: 15.8 - (lat.abs() - 38.0) * 0.35,
            precip_mm_hr: if idx == 0 { 0.2 } else { 0.0 },
            wind_80m_mps: 4.2 + (idx as f64) * 0.35,
            wind_80m_deg: 335.0,
            wind_850_mps: 8.4 + (idx as f64) * 0.45,
            wind_850_deg: 345.0,
            pm25_ugm3: base_pm,
            aod_550nm: 0.14,
            soil_moisture_m3m3: sm,
            cmip6_delta_t_c: ssp.canonical_delta_t_c(),
        })
        .collect()
}

/// Per-altitude Liechti/Kemp wind-profit decomposition along the active migratory bearing.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AltitudeWindProfitRow {
    pub height_m_asl: f64,
    pub wind_speed_mps: f64,
    pub tailwind_mps: f64,
    pub crosswind_mps: f64,
    pub passerine_ground_speed_mps: f64,
    pub passerine_wind_profit_mps: f64,
    pub passerine_range_km: f64,
}

/// Pennycuick (2008) / Breguet aerodynamic flight energetics & stopover refuel budget for a migratory guild.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaxonFlightBudget {
    pub guild_label: String,
    pub taxon_code: String,
    pub lean_mass_g: f64,
    pub fuel_load_pct: f64,
    pub airspeed_mr_mps: f64,
    pub metabolic_power_w: f64,
    pub energy_density_kj_per_g: f64,
    pub still_air_endurance_hr: f64,
    pub still_air_range_km: f64,
    pub optimal_altitude_m_asl: f64,
    pub optimal_tailwind_mps: f64,
    pub optimal_ground_speed_mps: f64,
    pub optimal_range_km: f64,
    pub wind_profit_pct: f64,
    pub stopover_refuel_days: f64,
}

/// Complete aerodynamic flight-energetics & altitude wind-profit audit for a flyway corridor and radar column.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlightEnergeticsReport {
    pub schema_version: String,
    pub region_code: String,
    pub region_label: String,
    pub doy: f64,
    pub flyway_bearing_deg: f64,
    pub cmip6_code: String,
    pub smoke_pm25_ugm3: f64,
    pub trophic_mismatch_days: f64,
    pub station_code: String,
    pub guilds: Vec<TaxonFlightBudget>,
    pub altitude_wind_profile: Vec<AltitudeWindProfitRow>,
}

/// Computes drift-compensated ground speed (m/s) along a desired migratory track given
/// airspeed `v_air_mps`, along-track tailwind `tailwind_mps`, and perpendicular crosswind `crosswind_mps`.
pub fn drift_compensated_ground_speed_mps(
    v_air_mps: f64,
    tailwind_mps: f64,
    crosswind_mps: f64,
) -> f64 {
    let va = v_air_mps.max(0.5);
    let perp = crosswind_mps.abs();
    let forward_air = if perp < va {
        (va * va - perp * perp).sqrt()
    } else {
        // Wind exceeds airspeed: full crabbing cannot cancel lateral drift; retain minimal forward progress
        0.25 * va
    };
    (forward_air + tailwind_mps).max(0.5)
}

/// Pennycuick-Breguet non-stop flight endurance (hr) and still-air range (km) from lean mass,
/// fuel fraction (0..1.2 of lean mass), metabolic flight power (W), airspeed (m/s), and
/// dry-lipid energy density (kJ/g; ~39.0 kJ/g for avian adipose fuel).
pub fn breguet_still_air_endurance_and_range(
    lean_mass_g: f64,
    fuel_fraction_of_lean: f64,
    metabolic_power_w: f64,
    airspeed_mr_mps: f64,
    energy_density_kj_per_g: f64,
) -> (f64, f64) {
    let f = fuel_fraction_of_lean.max(0.0);
    if f <= 0.0 || lean_mass_g <= 0.0 || metabolic_power_w <= 0.0 || airspeed_mr_mps <= 0.0 {
        return (0.0, 0.0);
    }
    // Breguet mass-decay correction: power scales as m^(7/6), so effective fuel mass integrates
    // with factor ln(1 + f) / f relative to constant-power full-mass burn.
    let breguet_factor = (1.0 + f).ln() / f;
    let total_energy_j = lean_mass_g * f * energy_density_kj_per_g.max(1.0) * 1000.0;
    let endurance_s = (total_energy_j / metabolic_power_w) * breguet_factor;
    let endurance_hr = endurance_s / 3600.0;
    let range_km = (airspeed_mr_mps * endurance_s) / 1000.0;
    (endurance_hr, range_km)
}

/// Computes Pennycuick / Breguet flight energetics and Liechti/Kemp altitude wind-profit budgets
/// across migratory passerines, shorebirds, hoary bats, and monarch butterflies for the given
/// corridor, day of year, climate scenario, smoke PM2.5 load, and vertical radar wind column.
pub fn compute_flight_energetics_audit(
    region: FlywayRegion,
    doy: f64,
    ssp: Cmip6Scenario,
    smoke_pm25_ugm3: f64,
    profile: &VerticalRadarProfile,
) -> FlightEnergeticsReport {
    let bearing_deg = annual_flyway_heading_deg(region, doy);
    let bearing_rad = bearing_deg.to_radians();
    let tx = bearing_rad.sin(); // East component of desired track
    let ty = bearing_rad.cos(); // North component of desired track
    let mismatch_days = compute_trophic_mismatch_days(ssp.canonical_delta_t_c(), smoke_pm25_ugm3);
    // Wildfire smoke PM2.5 imposes respiratory/navigational drag penalty up to 18%
    let smoke_penalty = 1.0 - (smoke_pm25_ugm3 / 400.0).clamp(0.0, 0.18);

    struct GuildSpec {
        label: &'static str,
        taxon_code: &'static str,
        lean_mass_g: f64,
        fuel_fraction: f64,
        airspeed_mr_mps: f64,
        power_w: f64,
        energy_kj_per_g: f64,
        daily_refuel_pct_of_lean: f64,
        max_alt_m: f64,
    }

    let specs = [
        GuildSpec {
            label: "Nocturnal Passerine (Swainson's Thrush / Warbler)",
            taxon_code: "bird_passerine",
            lean_mass_g: 28.0,
            fuel_fraction: 0.42,
            airspeed_mr_mps: 11.2,
            power_w: 3.10,
            energy_kj_per_g: 39.0,
            daily_refuel_pct_of_lean: 7.5,
            max_alt_m: 3600.0,
        },
        GuildSpec {
            label: "Long-Distance Shorebird (Sandpiper / Godwit)",
            taxon_code: "bird_shorebird",
            lean_mass_g: 145.0,
            fuel_fraction: 0.65,
            airspeed_mr_mps: 15.8,
            power_w: 11.4,
            energy_kj_per_g: 39.0,
            daily_refuel_pct_of_lean: 6.2,
            max_alt_m: 4000.0,
        },
        GuildSpec {
            label: "Migratory Tree Bat (Lasiurus cinereus)",
            taxon_code: "bat",
            lean_mass_g: 26.0,
            fuel_fraction: 0.28,
            airspeed_mr_mps: 9.4,
            power_w: 2.85,
            energy_kj_per_g: 38.5,
            daily_refuel_pct_of_lean: 6.0,
            max_alt_m: 1400.0,
        },
        GuildSpec {
            label: "Monarch Butterfly (Danaus plexippus)",
            taxon_code: "butterfly",
            lean_mass_g: 0.48,
            fuel_fraction: 0.35,
            airspeed_mr_mps: 4.8,
            power_w: 0.042,
            energy_kj_per_g: 37.5,
            daily_refuel_pct_of_lean: 9.0,
            max_alt_m: 1200.0,
        },
    ];

    let (pass_endurance_hr, _) = breguet_still_air_endurance_and_range(
        specs[0].lean_mass_g,
        specs[0].fuel_fraction,
        specs[0].power_w,
        specs[0].airspeed_mr_mps,
        specs[0].energy_kj_per_g,
    );

    let mut altitude_wind_profile = Vec::with_capacity(profile.bins.len());
    for bin in &profile.bins {
        let ws = bin.u_mps.hypot(bin.v_mps);
        let tailwind = bin.u_mps * tx + bin.v_mps * ty;
        let crosswind = bin.u_mps * ty - bin.v_mps * tx;
        let gs = drift_compensated_ground_speed_mps(specs[0].airspeed_mr_mps, tailwind, crosswind);
        let wp = gs - specs[0].airspeed_mr_mps;
        let range_km = gs * pass_endurance_hr * 3.6 * smoke_penalty;
        altitude_wind_profile.push(AltitudeWindProfitRow {
            height_m_asl: bin.height_m_asl,
            wind_speed_mps: ws,
            tailwind_mps: tailwind,
            crosswind_mps: crosswind,
            passerine_ground_speed_mps: gs,
            passerine_wind_profit_mps: wp,
            passerine_range_km: range_km,
        });
    }

    let mut guilds = Vec::with_capacity(specs.len());
    for sp in &specs {
        let (endurance_hr, still_range_km) = breguet_still_air_endurance_and_range(
            sp.lean_mass_g,
            sp.fuel_fraction,
            sp.power_w,
            sp.airspeed_mr_mps,
            sp.energy_kj_per_g,
        );
        let mut best_alt = 600.0_f64;
        let mut best_tw = 0.0_f64;
        let mut best_gs = sp.airspeed_mr_mps;
        let mut found_bin = false;

        for bin in &profile.bins {
            if bin.height_m_asl > sp.max_alt_m {
                continue;
            }
            let tw = bin.u_mps * tx + bin.v_mps * ty;
            let cw = bin.u_mps * ty - bin.v_mps * tx;
            let gs = drift_compensated_ground_speed_mps(sp.airspeed_mr_mps, tw, cw);
            if !found_bin || gs > best_gs {
                found_bin = true;
                best_alt = bin.height_m_asl;
                best_tw = tw;
                best_gs = gs;
            }
        }

        let optimal_range_km = best_gs * endurance_hr * 3.6 * smoke_penalty;
        let wind_profit_pct = if still_range_km > 1e-6 {
            ((optimal_range_km - still_range_km) / still_range_km) * 100.0
        } else {
            0.0
        };
        // Climate aridity / trophic mismatch slows stopover refueling rate
        let aridity_drag = 1.0 + 0.35 * ssp.canonical_aridity_index();
        let stopover_refuel_days =
            ((sp.fuel_fraction * 100.0) / sp.daily_refuel_pct_of_lean.max(0.5)) * aridity_drag;

        guilds.push(TaxonFlightBudget {
            guild_label: sp.label.to_string(),
            taxon_code: sp.taxon_code.to_string(),
            lean_mass_g: sp.lean_mass_g,
            fuel_load_pct: sp.fuel_fraction * 100.0,
            airspeed_mr_mps: sp.airspeed_mr_mps,
            metabolic_power_w: sp.power_w,
            energy_density_kj_per_g: sp.energy_kj_per_g,
            still_air_endurance_hr: endurance_hr,
            still_air_range_km: still_range_km,
            optimal_altitude_m_asl: best_alt,
            optimal_tailwind_mps: best_tw,
            optimal_ground_speed_mps: best_gs,
            optimal_range_km,
            wind_profit_pct,
            stopover_refuel_days,
        });
    }

    FlightEnergeticsReport {
        schema_version: "aeroflyway_flight_energetics_v1".to_string(),
        region_code: region.code().to_string(),
        region_label: region.label().to_string(),
        doy,
        flyway_bearing_deg: bearing_deg,
        cmip6_code: ssp.code().to_string(),
        smoke_pm25_ugm3,
        trophic_mismatch_days: mismatch_days,
        station_code: profile.station_code.clone(),
        guilds,
        altitude_wind_profile,
    }
}

/// Formats a `FlightEnergeticsReport` as pretty-printed JSON.
pub fn format_flight_energetics_json(report: &FlightEnergeticsReport) -> Result<String, String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| format!("Serialize flight energetics JSON failed: {e}"))
}

/// Formats guild flight budgets from a `FlightEnergeticsReport` as RFC 4180 CSV.
pub fn format_flight_energetics_csv(report: &FlightEnergeticsReport) -> String {
    let mut out = String::from(
        "region_code,doy,flyway_bearing_deg,cmip6_code,smoke_pm25_ugm3,station_code,taxon_code,guild_label,lean_mass_g,fuel_load_pct,airspeed_mr_mps,metabolic_power_w,still_air_endurance_hr,still_air_range_km,optimal_altitude_m_asl,optimal_tailwind_mps,optimal_ground_speed_mps,optimal_range_km,wind_profit_pct,stopover_refuel_days\n",
    );
    for g in &report.guilds {
        let escaped_label = format!("\"{}\"", g.guild_label.replace('"', "\"\""));
        out.push_str(&format!(
            "{},{:.1},{:.1},{},{:.1},{},{},{},{:.2},{:.1},{:.2},{:.3},{:.2},{:.1},{:.0},{:.2},{:.2},{:.1},{:.2},{:.2}\n",
            report.region_code,
            report.doy,
            report.flyway_bearing_deg,
            report.cmip6_code,
            report.smoke_pm25_ugm3,
            report.station_code,
            g.taxon_code,
            escaped_label,
            g.lean_mass_g,
            g.fuel_load_pct,
            g.airspeed_mr_mps,
            g.metabolic_power_w,
            g.still_air_endurance_hr,
            g.still_air_range_km,
            g.optimal_altitude_m_asl,
            g.optimal_tailwind_mps,
            g.optimal_ground_speed_mps,
            g.optimal_range_km,
            g.wind_profit_pct,
            g.stopover_refuel_days,
        ));
    }
    out
}

/// Single cut-in wind-speed threshold evaluation along the wind-turbine smart curtailment
/// Pareto frontier (Arnett et al. 2011 / Baerwald et al. 2009 + IEC Class II power curve).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CurtailmentSweepPoint {
    pub cut_in_mps: f64,
    pub bat_fatality_reduction_pct: f64,
    pub avian_risk_reduction_pct: f64,
    pub aep_loss_pct: f64,
    pub curtailed_night_hours_pct: f64,
    pub active_generation_mwh_per_mw_yr: f64,
    pub lost_generation_mwh_per_mw_yr: f64,
    pub fatality_reduction_per_pct_aep_loss: f64,
    pub is_pareto_knee: bool,
}

/// Complete Wind-Turbine Smart Curtailment & AEP-vs-Fatality Pareto Frontier report
/// for a flyway corridor, hub-height Rayleigh wind regime, and nocturnal temperature.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CurtailmentParetoReport {
    pub schema_version: String,
    pub region_code: String,
    pub region_label: String,
    pub doy: f64,
    pub mean_hub_wind_mps: f64,
    pub night_temp_c: f64,
    pub migration_season_fraction: f64,
    pub rated_wind_mps: f64,
    pub cut_out_mps: f64,
    pub baseline_aep_mwh_per_mw_yr: f64,
    pub recommended_cut_in_mps: f64,
    pub recommended_bat_reduction_pct: f64,
    pub recommended_aep_loss_pct: f64,
    pub sweep: Vec<CurtailmentSweepPoint>,
}

/// Rayleigh probability density function for hub-height wind speed `v >= 0` (m/s)
/// parameterized by mean wind speed `mean_v_mps > 0`.
pub fn rayleigh_wind_pdf(v_mps: f64, mean_v_mps: f64) -> f64 {
    if v_mps < 0.0 || mean_v_mps <= 0.0 {
        return 0.0;
    }
    let m2 = mean_v_mps * mean_v_mps;
    let coeff = std::f64::consts::FRAC_PI_2 * v_mps / m2;
    let exponent = -std::f64::consts::FRAC_PI_4 * (v_mps * v_mps) / m2;
    coeff * exponent.exp()
}

/// Normalized IEC Class II wind-turbine power curve `P(v) / P_rated` in `[0, 1]`.
pub fn iec_normalized_turbine_power(
    v_mps: f64,
    cut_in_mps: f64,
    rated_mps: f64,
    cut_out_mps: f64,
) -> f64 {
    if v_mps < cut_in_mps || v_mps > cut_out_mps || rated_mps <= cut_in_mps {
        return 0.0;
    }
    if v_mps >= rated_mps {
        return 1.0;
    }
    let v3 = v_mps.powi(3);
    let ci3 = cut_in_mps.powi(3);
    let r3 = rated_mps.powi(3);
    ((v3 - ci3) / (r3 - ci3)).clamp(0.0, 1.0)
}

/// Computes the 11-point (`3.0..=8.0 m/s` in `0.5 m/s` steps) Wind-Turbine Smart Curtailment
/// & AEP-vs-Fatality Pareto Frontier audit using a Rayleigh wind distribution, IEC Class II
/// power curve, and Arnett et al. (2011) / Baerwald et al. (2009) nocturnal bat/avian activity kernels.
pub fn compute_curtailment_pareto_audit(
    region: FlywayRegion,
    doy: f64,
    mean_hub_wind_mps: f64,
    night_temp_c: f64,
) -> CurtailmentParetoReport {
    let mean_v = mean_hub_wind_mps.clamp(3.0, 15.0);
    let temp_c = night_temp_c.clamp(-10.0, 40.0);
    let base_cut_in = 3.0_f64;
    let rated_mps = 12.0_f64;
    let cut_out_mps = 25.0_f64;
    // Active nocturnal migration curtailment window (~140 autumn/spring nights x 8h / 8760h)
    let migration_season_fraction = 0.128_f64;
    let hours_per_year = 8760.0_f64;

    // Temperature gating for migratory tree bats (activity drops steeply below 10C)
    let temp_activity_gate = 1.0 / (1.0 + (-(temp_c - 10.0) / 2.2).exp());

    // Numerical quadrature over v in [0, 28] m/s with dv = 0.05 m/s (560 midpoint panels)
    let n_steps = 560usize;
    let v_max = 28.0_f64;
    let dv = v_max / n_steps as f64;

    let mut total_baseline_cf = 0.0_f64;
    let mut total_bat_exposure = 0.0_f64;
    let mut total_avian_exposure = 0.0_f64;

    for i in 0..n_steps {
        let v = (i as f64 + 0.5) * dv;
        let pdf = rayleigh_wind_pdf(v, mean_v);
        let p_base = iec_normalized_turbine_power(v, base_cut_in, rated_mps, cut_out_mps);
        total_baseline_cf += pdf * p_base * dv;
        if v >= base_cut_in && v <= cut_out_mps {
            // Arnett (2011): bat rotor activity peaks at low winds (3-5.5 m/s) and decays steeply above 6 m/s
            let bat_kernel = (-(v - base_cut_in).max(0.0) / 1.85).exp() * temp_activity_gate;
            // Nocturnal passerines fly across broader winds (3-11 m/s) with shallower decay
            let avian_kernel = (-(v - base_cut_in).max(0.0) / 5.5).exp();
            total_bat_exposure += pdf * bat_kernel * dv;
            total_avian_exposure += pdf * avian_kernel * dv;
        }
    }

    let baseline_aep_mwh_per_mw_yr = (total_baseline_cf * hours_per_year).max(1.0);
    let thresholds: [f64; 11] = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0];
    let mut sweep = Vec::with_capacity(thresholds.len());

    for &cut_in in &thresholds {
        let mut curtailed_cf = 0.0_f64;
        let mut curtailed_prob = 0.0_f64;
        let mut avoided_bat = 0.0_f64;
        let mut avoided_avian = 0.0_f64;

        for i in 0..n_steps {
            let v = (i as f64 + 0.5) * dv;
            if v >= base_cut_in && v < cut_in {
                let pdf = rayleigh_wind_pdf(v, mean_v);
                let p_base = iec_normalized_turbine_power(v, base_cut_in, rated_mps, cut_out_mps);
                curtailed_cf += pdf * p_base * dv;
                curtailed_prob += pdf * dv;
                let bat_kernel = (-(v - base_cut_in).max(0.0) / 1.85).exp() * temp_activity_gate;
                let avian_kernel = (-(v - base_cut_in).max(0.0) / 5.5).exp();
                avoided_bat += pdf * bat_kernel * dv;
                avoided_avian += pdf * avian_kernel * dv;
            }
        }

        let bat_fatality_reduction_pct = if total_bat_exposure > 1e-12 {
            (100.0 * avoided_bat / total_bat_exposure).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let avian_risk_reduction_pct = if total_avian_exposure > 1e-12 {
            (100.0 * avoided_avian / total_avian_exposure).clamp(0.0, 100.0)
        } else {
            0.0
        };

        let lost_mwh = curtailed_cf * hours_per_year * migration_season_fraction;
        let aep_loss_pct = (100.0 * lost_mwh / baseline_aep_mwh_per_mw_yr).clamp(0.0, 100.0);
        let active_mwh = (baseline_aep_mwh_per_mw_yr - lost_mwh).max(0.0);
        let curtailed_night_hours_pct = (100.0 * curtailed_prob).clamp(0.0, 100.0);
        let efficiency = if aep_loss_pct > 1e-6 {
            bat_fatality_reduction_pct / aep_loss_pct
        } else {
            0.0
        };

        sweep.push(CurtailmentSweepPoint {
            cut_in_mps: cut_in,
            bat_fatality_reduction_pct,
            avian_risk_reduction_pct,
            aep_loss_pct,
            curtailed_night_hours_pct,
            active_generation_mwh_per_mw_yr: active_mwh,
            lost_generation_mwh_per_mw_yr: lost_mwh,
            fatality_reduction_per_pct_aep_loss: efficiency,
            is_pareto_knee: false,
        });
    }

    // Select Pareto knee minimizing Euclidean distance to utopia (100% bat reduction, 0% AEP loss)
    // with AEP loss scaled to [0, 1] over the observed max loss.
    let max_loss = sweep
        .iter()
        .map(|p| p.aep_loss_pct)
        .fold(0.0_f64, f64::max)
        .max(1e-6);
    let mut best_idx = 0usize;
    let mut best_dist = f64::INFINITY;
    for (idx, pt) in sweep.iter().enumerate() {
        let dx = 1.0 - (pt.bat_fatality_reduction_pct / 100.0);
        let dy = pt.aep_loss_pct / max_loss;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx;
        }
    }
    if let Some(knee) = sweep.get_mut(best_idx) {
        knee.is_pareto_knee = true;
    }
    let (recommended_cut_in_mps, recommended_bat_reduction_pct, recommended_aep_loss_pct) = sweep
        .get(best_idx)
        .map(|p| (p.cut_in_mps, p.bat_fatality_reduction_pct, p.aep_loss_pct))
        .unwrap_or((5.0, 0.0, 0.0));

    CurtailmentParetoReport {
        schema_version: "aeroflyway_curtailment_pareto_v1".to_string(),
        region_code: region.code().to_string(),
        region_label: region.label().to_string(),
        doy: doy.clamp(1.0, 365.0),
        mean_hub_wind_mps: mean_v,
        night_temp_c: temp_c,
        migration_season_fraction,
        rated_wind_mps: rated_mps,
        cut_out_mps,
        baseline_aep_mwh_per_mw_yr,
        recommended_cut_in_mps,
        recommended_bat_reduction_pct,
        recommended_aep_loss_pct,
        sweep,
    }
}

/// Formats a `CurtailmentParetoReport` as pretty-printed JSON.
pub fn format_curtailment_pareto_json(report: &CurtailmentParetoReport) -> Result<String, String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| format!("Serialize curtailment Pareto JSON failed: {e}"))
}

/// Formats a `CurtailmentParetoReport` as RFC 4180 CSV.
pub fn format_curtailment_pareto_csv(report: &CurtailmentParetoReport) -> String {
    let mut out = String::from(
        "region_code,doy,mean_hub_wind_mps,night_temp_c,cut_in_mps,bat_fatality_reduction_pct,avian_risk_reduction_pct,aep_loss_pct,curtailed_night_hours_pct,active_mwh_per_mw_yr,lost_mwh_per_mw_yr,bat_red_per_pct_aep_loss,is_pareto_knee\n",
    );
    for p in &report.sweep {
        out.push_str(&format!(
            "{},{:.1},{:.2},{:.1},{:.1},{:.2},{:.2},{:.4},{:.2},{:.2},{:.2},{:.2},{}\n",
            report.region_code,
            report.doy,
            report.mean_hub_wind_mps,
            report.night_temp_c,
            p.cut_in_mps,
            p.bat_fatality_reduction_pct,
            p.avian_risk_reduction_pct,
            p.aep_loss_pct,
            p.curtailed_night_hours_pct,
            p.active_generation_mwh_per_mw_yr,
            p.lost_generation_mwh_per_mw_yr,
            p.fatality_reduction_per_pct_aep_loss,
            p.is_pareto_knee
        ));
    }
    out
}

/// Severity classification of spring green-wave vs. migratory arrival trophic mismatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrophicMismatchSeverity {
    Synchronized,
    MildLag,
    ModerateMismatch,
    SevereMismatch,
}

impl TrophicMismatchSeverity {
    pub fn as_str(self) -> &'static str {
        match self {
            TrophicMismatchSeverity::Synchronized => "Synchronized",
            TrophicMismatchSeverity::MildLag => "Mild Lag",
            TrophicMismatchSeverity::ModerateMismatch => "Moderate Mismatch",
            TrophicMismatchSeverity::SevereMismatch => "Severe Mismatch",
        }
    }

    pub fn from_mismatch_days(days: f64) -> Self {
        let abs_d = days.abs();
        if abs_d < 3.0 {
            TrophicMismatchSeverity::Synchronized
        } else if abs_d < 7.0 {
            TrophicMismatchSeverity::MildLag
        } else if abs_d < 13.0 {
            TrophicMismatchSeverity::ModerateMismatch
        } else {
            TrophicMismatchSeverity::SevereMismatch
        }
    }
}

/// Guild-specific phenological arrival shift & trophic overlap diagnostic under climate warming.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GuildPhenologyShift {
    pub guild_id: String,
    pub guild_label: String,
    pub cue_strategy: String,
    pub baseline_arrival_doy: f64,
    pub projected_arrival_doy: f64,
    pub arrival_advance_days: f64,
    pub resource_advance_days: f64,
    pub trophic_mismatch_days: f64,
    pub gaussian_breeding_overlap_pct: f64,
    pub autumn_departure_delay_days: f64,
    pub severity: TrophicMismatchSeverity,
}

/// Multi-guild 365-day phenology shift & spring green-wave trophic mismatch audit report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhenologyMismatchReport {
    pub schema_version: String,
    pub region_code: String,
    pub region_label: String,
    pub ssp_code: String,
    pub ssp_label: String,
    pub effective_warming_c: f64,
    pub corridor_lat_amplification: f64,
    pub baseline_green_wave_doy: f64,
    pub projected_green_wave_doy: f64,
    pub green_wave_advance_days: f64,
    pub severe_mismatch_guild_count: usize,
    pub mean_breeding_overlap_pct: f64,
    pub guilds: Vec<GuildPhenologyShift>,
}

/// Computes 365-day phenological spring green-wave advance vs. taxon-specific arrival plasticity
/// (Both et al. 2006 / Mayor et al. 2017 / Usui et al. 2017), quantifying trophic mismatch days
/// and Gaussian breeding-window overlap `exp(-Delta_t^2 / (4 * sigma^2))` across 4 migratory guilds.
pub fn compute_phenology_mismatch_audit(
    region: FlywayRegion,
    ssp: Cmip6Scenario,
    custom_temp_offset_c: f64,
) -> PhenologyMismatchReport {
    let base_dt = ssp.canonical_delta_t_c();
    let offset = if custom_temp_offset_c.is_finite() {
        custom_temp_offset_c.clamp(-2.0, 8.0)
    } else {
        0.0
    };
    let effective_warming_c = (base_dt + offset).max(0.0);

    // Corridor latitude-dependent polar amplification and baseline spring green-wave DOY
    let (corridor_lat_amplification, baseline_green_wave_doy) = match region {
        FlywayRegion::PacificAmericas => (1.18, 108.0),
        FlywayRegion::CentralAmericasPlatte => (1.24, 114.0),
        FlywayRegion::AtlanticAmericas => (1.20, 112.0),
        FlywayRegion::EastAtlanticPalearctic => (1.32, 118.0),
        FlywayRegion::EastAsianAustralasian => (1.26, 116.0),
    };

    let regional_dt = effective_warming_c * corridor_lat_amplification;
    // Spring vegetation/insect emergence advances ~4.9 days per deg C of regional spring warming
    let green_wave_advance_days = 4.9 * regional_dt;
    let projected_green_wave_doy = (baseline_green_wave_doy - green_wave_advance_days).clamp(30.0, 180.0);

    // (id, label, cue, arrival_offset_from_gw, plasticity_days_per_c, resource_sigma_days, autumn_delay_per_c)
    let specs: [(&str, &str, &str, f64, f64, f64, f64); 4] = [
        (
            "bird_long_dist_passerine",
            "Long-Distance Nocturnal Passerines",
            "Photoperiod-constrained circannual clock",
            4.0,
            1.25,
            12.5,
            1.6,
        ),
        (
            "bird_arctic_shorebird",
            "Arctic-Breeding Shorebirds",
            "Photoperiod + high-latitude staging",
            14.0,
            1.65,
            10.0,
            1.2,
        ),
        (
            "bat_migratory_tree",
            "Migratory Tree Bats (Lasiurus / Nyctalus)",
            "Thermal emergence + insect prey cue",
            -2.0,
            3.55,
            15.0,
            2.8,
        ),
        (
            "butterfly_monarch",
            "Migratory Lepidoptera / Monarchs",
            "Growing-Degree-Day (GDD) thermal tracking",
            -6.0,
            4.25,
            14.0,
            3.4,
        ),
    ];

    let mut guilds = Vec::with_capacity(specs.len());
    let mut severe_mismatch_guild_count = 0usize;
    let mut overlap_sum = 0.0_f64;

    for (gid, label, cue, arr_off, plasticity, sigma_days, aut_delay_per_c) in specs {
        let baseline_arrival_doy = baseline_green_wave_doy + arr_off;
        // Arctic shorebirds experience stronger breeding-ground amplification (+25% resource advance)
        let resource_advance_days = if gid == "bird_arctic_shorebird" {
            green_wave_advance_days * 1.25
        } else {
            green_wave_advance_days
        };
        let arrival_advance_days = plasticity * regional_dt;
        let projected_arrival_doy = (baseline_arrival_doy - arrival_advance_days).clamp(25.0, 200.0);
        let trophic_mismatch_days = (resource_advance_days - arrival_advance_days).max(0.0);

        // Analytical overlap of two equal-width Gaussian phenology curves: exp(-delta^2 / (4 * sigma^2))
        let denom = (4.0 * sigma_days * sigma_days).max(1.0);
        let gaussian_breeding_overlap_pct =
            (100.0 * (-(trophic_mismatch_days * trophic_mismatch_days) / denom).exp())
                .clamp(0.0, 100.0);
        let autumn_departure_delay_days = aut_delay_per_c * regional_dt;
        let severity = TrophicMismatchSeverity::from_mismatch_days(trophic_mismatch_days);
        if severity == TrophicMismatchSeverity::SevereMismatch {
            severe_mismatch_guild_count += 1;
        }
        overlap_sum += gaussian_breeding_overlap_pct;

        guilds.push(GuildPhenologyShift {
            guild_id: gid.to_string(),
            guild_label: label.to_string(),
            cue_strategy: cue.to_string(),
            baseline_arrival_doy,
            projected_arrival_doy,
            arrival_advance_days,
            resource_advance_days,
            trophic_mismatch_days,
            gaussian_breeding_overlap_pct,
            autumn_departure_delay_days,
            severity,
        });
    }

    let mean_breeding_overlap_pct = if guilds.is_empty() {
        100.0
    } else {
        overlap_sum / guilds.len() as f64
    };

    PhenologyMismatchReport {
        schema_version: "aeroflyway_phenology_mismatch_v1".to_string(),
        region_code: region.code().to_string(),
        region_label: region.label().to_string(),
        ssp_code: ssp.code().to_string(),
        ssp_label: ssp.label().to_string(),
        effective_warming_c,
        corridor_lat_amplification,
        baseline_green_wave_doy,
        projected_green_wave_doy,
        green_wave_advance_days,
        severe_mismatch_guild_count,
        mean_breeding_overlap_pct,
        guilds,
    }
}

/// Formats a `PhenologyMismatchReport` as pretty-printed JSON.
pub fn format_phenology_mismatch_json(report: &PhenologyMismatchReport) -> Result<String, String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| format!("Serialize phenology mismatch JSON failed: {e}"))
}

/// Formats a `PhenologyMismatchReport` as RFC 4180 CSV.
pub fn format_phenology_mismatch_csv(report: &PhenologyMismatchReport) -> String {
    let mut out = String::from(
        "region_code,ssp_code,effective_warming_c,corridor_lat_amplification,baseline_green_wave_doy,projected_green_wave_doy,guild_id,guild_label,baseline_arrival_doy,projected_arrival_doy,arrival_advance_days,resource_advance_days,trophic_mismatch_days,gaussian_breeding_overlap_pct,autumn_departure_delay_days,severity\n",
    );
    for g in &report.guilds {
        out.push_str(&format!(
            "{},{},{:.2},{:.2},{:.1},{:.1},{},\"{}\",{:.1},{:.1},{:.2},{:.2},{:.2},{:.2},{:.2},{}\n",
            report.region_code,
            report.ssp_code,
            report.effective_warming_c,
            report.corridor_lat_amplification,
            report.baseline_green_wave_doy,
            report.projected_green_wave_doy,
            g.guild_id,
            g.guild_label,
            g.baseline_arrival_doy,
            g.projected_arrival_doy,
            g.arrival_advance_days,
            g.resource_advance_days,
            g.trophic_mismatch_days,
            g.gaussian_breeding_overlap_pct,
            g.autumn_departure_delay_days,
            g.severity.as_str()
        ));
    }
    out
}

/// Ecological-trap severity tier for an urban VIIRS skyglow dome under nocturnal migration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkyglowTrapSeverity {
    Low,
    Elevated,
    Severe,
    Critical,
}

impl SkyglowTrapSeverity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Elevated => "elevated",
            Self::Severe => "severe",
            Self::Critical => "critical",
        }
    }
}

/// Dome-level VIIRS nighttime skyglow, Falchi (2016) Bortle scale, Kyba (2011) cloud-amplified
/// radiance, and Van Doren (2021) Lights-Out collision mitigation diagnostics.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkyglowDomeAuditRow {
    pub city_name: String,
    pub lat: f64,
    pub lon: f64,
    pub nominal_radius_km: f64,
    pub peak_radiance_nw_cm2_sr: f64,
    pub glass_hazard_index: f64,
    pub baseline_zenith_radiance_nw: f64,
    pub mitigated_zenith_radiance_nw: f64,
    pub falchi_art_to_nat_ratio: f64,
    pub bortle_class_baseline: u8,
    pub bortle_class_mitigated: u8,
    pub attraction_radius_km: f64,
    pub entrainment_prob_baseline: f64,
    pub entrainment_prob_mitigated: f64,
    pub baseline_collision_index: f64,
    pub mitigated_collision_index: f64,
    pub avoided_collision_pct: f64,
    pub trap_severity: SkyglowTrapSeverity,
}

/// One step in the 6-level BirdCast `Lights-Out` curfew policy sweep (`0%..100%`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkyglowCurfewSweepPoint {
    pub lights_out_pct: f64,
    pub mean_mitigated_radiance_nw: f64,
    pub mean_entrainment_prob: f64,
    pub corridor_avoided_collision_pct: f64,
    pub marginal_reduction_per_10pct: f64,
}

/// Corridor-wide VIIRS Nighttime Skyglow & BirdCast `Lights-Out` Mitigation Audit report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkyglowMitigationReport {
    pub schema_version: String,
    pub region_code: String,
    pub region_label: String,
    pub hour_local: f64,
    pub cloud_cover_frac: f64,
    pub cloud_amplification_factor: f64,
    pub lights_out_pct: f64,
    pub priority_dome_city: String,
    pub corridor_avoided_collision_pct: f64,
    pub mean_baseline_radiance_nw: f64,
    pub mean_mitigated_radiance_nw: f64,
    pub severe_or_critical_dome_count: usize,
    pub domes: Vec<SkyglowDomeAuditRow>,
    pub curfew_sweep: Vec<SkyglowCurfewSweepPoint>,
}

fn bortle_class_from_radiance_nw(rad_nw: f64) -> u8 {
    // Converts VIIRS zenith radiance (nW/cm^2/sr) to discrete Bortle Dark-Sky classes (1-9)
    // via Falchi et al. (2016) zenith artificial-to-natural luminance mapping.
    let r = rad_nw.max(0.0);
    if r >= 80.0 {
        9
    } else if r >= 45.0 {
        8
    } else if r >= 22.0 {
        7
    } else if r >= 10.0 {
        6
    } else if r >= 4.0 {
        5
    } else if r >= 1.5 {
        4
    } else if r >= 0.5 {
        3
    } else if r >= 0.15 {
        2
    } else {
        1
    }
}

/// Computes a corridor-wide VIIRS nighttime skyglow & BirdCast `Lights-Out` collision mitigation
/// audit across all metropolitan domes in `region`, incorporating Kyba et al. (2011) overcast
/// cloud-amplification, Falchi et al. (2016) Bortle classification, and Van Doren et al. (2021)
/// non-linear window-lit collision reduction.
pub fn compute_skyglow_mitigation_audit(
    region: FlywayRegion,
    lights_out_pct: f64,
    cloud_cover_frac: f64,
    hour_local: f64,
) -> SkyglowMitigationReport {
    let lo_pct = if lights_out_pct.is_finite() {
        lights_out_pct.clamp(0.0, 100.0)
    } else {
        85.0
    };
    let cloud = if cloud_cover_frac.is_finite() {
        cloud_cover_frac.clamp(0.0, 1.0)
    } else {
        0.25
    };
    let hour = if hour_local.is_finite() {
        hour_local.rem_euclid(24.0)
    } else {
        1.0
    };

    // Kyba et al. (2011) overcast skyglow amplification factor (1.0x clear -> ~3.8x dense low cloud)
    let cloud_amp = 1.0 + 2.8 * cloud.powf(1.4);
    let domes_raw = crate::basemap::skyglow_domes_for_region(region);
    let avoided_policy = compute_lights_out_collision_reduction_pct(lo_pct);

    let mut domes = Vec::with_capacity(domes_raw.len());
    let mut sum_base_rad = 0.0;
    let mut sum_mit_rad = 0.0;
    let mut severe_count = 0usize;

    for d in &domes_raw {
        let base_rad = effective_skyglow_radiance_nw(
            d.peak_radiance_nw_cm2_sr,
            hour,
            true,
            0.0,
            cloud_amp,
        );
        let mit_rad = effective_skyglow_radiance_nw(
            d.peak_radiance_nw_cm2_sr,
            hour,
            true,
            lo_pct,
            cloud_amp,
        );
        // Falchi et al. (2016): 1 nW/cm^2/sr ~ 0.064 mcd/m^2 vs natural 0.174 mcd/m^2 background
        let falchi_ratio = (mit_rad * 0.064) / 0.174;
        let bortle_base = bortle_class_from_radiance_nw(base_rad);
        let bortle_mit = bortle_class_from_radiance_nw(mit_rad);
        let attraction_radius_km =
            d.radius_km * (mit_rad.max(0.2) / d.peak_radiance_nw_cm2_sr.max(1.0)).sqrt().clamp(0.25, 2.2);

        let entrain_base =
            (1.0 - (-0.014 * base_rad * (0.65 + 0.5 * d.glass_hazard_index)).exp()).clamp(0.0, 0.99);
        let entrain_mit =
            (1.0 - (-0.014 * mit_rad * (0.65 + 0.5 * d.glass_hazard_index)).exp()).clamp(0.0, 0.99);

        let base_coll = d.glass_hazard_index * (base_rad / 50.0).max(0.05).powf(0.84) * 100.0;
        let mit_coll = base_coll * (1.0 - avoided_policy / 100.0);
        let avoided_pct = if base_coll > 1e-9 {
            100.0 * (1.0 - mit_coll / base_coll)
        } else {
            0.0
        };

        let trap_severity = if mit_coll >= 90.0 {
            SkyglowTrapSeverity::Critical
        } else if mit_coll >= 45.0 {
            SkyglowTrapSeverity::Severe
        } else if mit_coll >= 18.0 {
            SkyglowTrapSeverity::Elevated
        } else {
            SkyglowTrapSeverity::Low
        };
        if matches!(
            trap_severity,
            SkyglowTrapSeverity::Severe | SkyglowTrapSeverity::Critical
        ) {
            severe_count += 1;
        }
        sum_base_rad += base_rad;
        sum_mit_rad += mit_rad;

        domes.push(SkyglowDomeAuditRow {
            city_name: d.city_name.to_string(),
            lat: d.lat,
            lon: d.lon,
            nominal_radius_km: d.radius_km,
            peak_radiance_nw_cm2_sr: d.peak_radiance_nw_cm2_sr,
            glass_hazard_index: d.glass_hazard_index,
            baseline_zenith_radiance_nw: base_rad,
            mitigated_zenith_radiance_nw: mit_rad,
            falchi_art_to_nat_ratio: falchi_ratio,
            bortle_class_baseline: bortle_base,
            bortle_class_mitigated: bortle_mit,
            attraction_radius_km,
            entrainment_prob_baseline: entrain_base,
            entrainment_prob_mitigated: entrain_mit,
            baseline_collision_index: base_coll,
            mitigated_collision_index: mit_coll,
            avoided_collision_pct: avoided_pct,
            trap_severity,
        });
    }

    // Rank domes highest baseline collision hazard first so priority target is index 0
    domes.sort_by(|a, b| {
        b.baseline_collision_index
            .total_cmp(&a.baseline_collision_index)
    });
    let priority_dome_city = domes
        .first()
        .map(|d| d.city_name.clone())
        .unwrap_or_else(|| "None".to_string());

    let n = domes.len().max(1) as f64;
    let sweep_levels = [0.0_f64, 25.0, 50.0, 75.0, 85.0, 100.0];
    let mut curfew_sweep = Vec::with_capacity(sweep_levels.len());
    let mut prev_lvl = 0.0_f64;
    let mut prev_red = 0.0_f64;
    for (idx, &lvl) in sweep_levels.iter().enumerate() {
        let red = compute_lights_out_collision_reduction_pct(lvl);
        let mut rad_acc = 0.0;
        let mut ent_acc = 0.0;
        for d in &domes_raw {
            let r = effective_skyglow_radiance_nw(
                d.peak_radiance_nw_cm2_sr,
                hour,
                true,
                lvl,
                cloud_amp,
            );
            rad_acc += r;
            ent_acc += (1.0 - (-0.014 * r * (0.65 + 0.5 * d.glass_hazard_index)).exp()).clamp(0.0, 0.99);
        }
        let marginal = if idx == 0 {
            0.0
        } else {
            ((red - prev_red) / ((lvl - prev_lvl).max(1.0) / 10.0)).max(0.0)
        };
        curfew_sweep.push(SkyglowCurfewSweepPoint {
            lights_out_pct: lvl,
            mean_mitigated_radiance_nw: rad_acc / n,
            mean_entrainment_prob: ent_acc / n,
            corridor_avoided_collision_pct: red,
            marginal_reduction_per_10pct: marginal,
        });
        prev_lvl = lvl;
        prev_red = red;
    }

    SkyglowMitigationReport {
        schema_version: "aeroflyway_skyglow_audit_v1".to_string(),
        region_code: region.code().to_string(),
        region_label: region.label().to_string(),
        hour_local: hour,
        cloud_cover_frac: cloud,
        cloud_amplification_factor: cloud_amp,
        lights_out_pct: lo_pct,
        priority_dome_city,
        corridor_avoided_collision_pct: avoided_policy,
        mean_baseline_radiance_nw: sum_base_rad / n,
        mean_mitigated_radiance_nw: sum_mit_rad / n,
        severe_or_critical_dome_count: severe_count,
        domes,
        curfew_sweep,
    }
}

/// Formats a `SkyglowMitigationReport` as pretty-printed JSON.
pub fn format_skyglow_audit_json(report: &SkyglowMitigationReport) -> Result<String, String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| format!("Serialize skyglow audit JSON failed: {e}"))
}

/// Formats a `SkyglowMitigationReport` dome table as RFC 4180 CSV.
pub fn format_skyglow_audit_csv(report: &SkyglowMitigationReport) -> String {
    let mut out = String::from(
        "region_code,hour_local,cloud_cover_frac,cloud_amplification_factor,lights_out_pct,city_name,lat,lon,peak_radiance_nw_cm2_sr,glass_hazard_index,baseline_zenith_radiance_nw,mitigated_zenith_radiance_nw,falchi_art_to_nat_ratio,bortle_class_baseline,bortle_class_mitigated,attraction_radius_km,entrainment_prob_baseline,entrainment_prob_mitigated,baseline_collision_index,mitigated_collision_index,avoided_collision_pct,trap_severity\n",
    );
    for d in &report.domes {
        out.push_str(&format!(
            "{},{:.1},{:.2},{:.3},{:.1},\"{}\",{:.4},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{:.2},{:.4},{:.4},{:.2},{:.2},{:.2},{}\n",
            report.region_code,
            report.hour_local,
            report.cloud_cover_frac,
            report.cloud_amplification_factor,
            report.lights_out_pct,
            d.city_name,
            d.lat,
            d.lon,
            d.peak_radiance_nw_cm2_sr,
            d.glass_hazard_index,
            d.baseline_zenith_radiance_nw,
            d.mitigated_zenith_radiance_nw,
            d.falchi_art_to_nat_ratio,
            d.bortle_class_baseline,
            d.bortle_class_mitigated,
            d.attraction_radius_km,
            d.entrainment_prob_baseline,
            d.entrainment_prob_mitigated,
            d.baseline_collision_index,
            d.mitigated_collision_index,
            d.avoided_collision_pct,
            d.trap_severity.as_str()
        ));
    }
    out
}

#[cfg(test)]
mod energetics_tests {
    use super::*;
    use crate::ingest::RadarAltitudeBin;

    #[test]
    fn breguet_zero_fuel_gives_zero_range_and_positive_fuel_scales_monotonically() {
        let (h0, r0) = breguet_still_air_endurance_and_range(28.0, 0.0, 3.1, 11.2, 39.0);
        assert_eq!(h0, 0.0);
        assert_eq!(r0, 0.0);

        let (h1, r1) = breguet_still_air_endurance_and_range(28.0, 0.25, 3.1, 11.2, 39.0);
        let (h2, r2) = breguet_still_air_endurance_and_range(28.0, 0.50, 3.1, 11.2, 39.0);
        assert!(h1 > 10.0 && h2 > h1);
        assert!(r1 > 500.0 && r2 > r1);
    }

    #[test]
    fn wind_profit_selects_tailwind_altitude_and_beats_headwind() {
        let bearing = annual_flyway_heading_deg(FlywayRegion::AtlanticAmericas, 272.0);
        let rad = bearing.to_radians();
        let tx = rad.sin();
        let ty = rad.cos();

        let prof = VerticalRadarProfile {
            station_code: "KDOX".to_string(),
            station_name: "Dover DE".to_string(),
            network_label: "NEXRAD".to_string(),
            lat: 38.82,
            lon: -75.44,
            antenna_elev_m: 30.0,
            observed_at: "2026-09-29T04:00:00Z".to_string(),
            source_tag: "synthetic-test".to_string(),
            bins: vec![
                RadarAltitudeBin {
                    height_m_asl: 400.0,
                    bird_density_per_km3: 20.0,
                    u_mps: -4.0 * tx,
                    v_mps: -4.0 * ty,
                    reflectivity_eta: 150.0,
                    sd_vvp_mps: 3.1,
                },
                RadarAltitudeBin {
                    height_m_asl: 1000.0,
                    bird_density_per_km3: 45.0,
                    u_mps: 6.5 * tx,
                    v_mps: 6.5 * ty,
                    reflectivity_eta: 320.0,
                    sd_vvp_mps: 3.4,
                },
            ],
            mtr_birds_km_hr: 1200.0,
            peak_altitude_m_asl: 1000.0,
        };

        let report = compute_flight_energetics_audit(
            FlywayRegion::AtlanticAmericas,
            272.0,
            Cmip6Scenario::BaselineHistorical,
            0.0,
            &prof,
        );
        assert_eq!(report.schema_version, "aeroflyway_flight_energetics_v1");
        assert_eq!(report.guilds.len(), 4);
        assert_eq!(report.altitude_wind_profile.len(), 2);

        let pass = &report.guilds[0];
        assert!((pass.optimal_altitude_m_asl - 1000.0).abs() < 1e-6);
        assert!(pass.optimal_tailwind_mps > 6.0);
        assert!(pass.optimal_range_km > pass.still_air_range_km);
        assert!(pass.wind_profit_pct > 40.0);

        let json = format_flight_energetics_json(&report).expect("json format succeeds");
        assert!(json.contains("aeroflyway_flight_energetics_v1"));
        let csv = format_flight_energetics_csv(&report);
        assert!(csv.contains("bird_passerine"));
        assert!(csv.contains("wind_profit_pct"));
    }

    #[test]
    fn curtailment_pareto_audit_scales_monotonically_and_hits_arnett_band() {
        let rep = compute_curtailment_pareto_audit(FlywayRegion::AtlanticAmericas, 272.0, 7.2, 16.0);
        assert_eq!(rep.schema_version, "aeroflyway_curtailment_pareto_v1");
        assert_eq!(rep.sweep.len(), 11);
        assert!(rep.baseline_aep_mwh_per_mw_yr > 2000.0);

        // 3.0 m/s baseline should have 0% reduction and 0% AEP loss
        assert_eq!(rep.sweep[0].bat_fatality_reduction_pct, 0.0);
        assert_eq!(rep.sweep[0].aep_loss_pct, 0.0);

        for w in rep.sweep.windows(2) {
            assert!(w[1].bat_fatality_reduction_pct >= w[0].bat_fatality_reduction_pct);
            assert!(w[1].avian_risk_reduction_pct >= w[0].avian_risk_reduction_pct);
            assert!(w[1].aep_loss_pct >= w[0].aep_loss_pct);
        }

        // Arnett (2011) benchmark: 5.0 m/s cut-in achieves >=45% bat reduction with <2% annual AEP loss
        let p5 = rep
            .sweep
            .iter()
            .find(|p| (p.cut_in_mps - 5.0).abs() < 1e-6)
            .expect("5.0 m/s sweep point");
        assert!(
            p5.bat_fatality_reduction_pct >= 45.0,
            "5.0 m/s bat reduction ({}) too low",
            p5.bat_fatality_reduction_pct
        );
        assert!(
            p5.aep_loss_pct <= 2.5,
            "5.0 m/s AEP loss ({}) too high",
            p5.aep_loss_pct
        );

        let knee_count = rep.sweep.iter().filter(|p| p.is_pareto_knee).count();
        assert_eq!(knee_count, 1);
        assert!(rep.recommended_cut_in_mps >= 4.5 && rep.recommended_cut_in_mps <= 6.5);

        let json = format_curtailment_pareto_json(&rep).expect("serialize curtailment json");
        assert!(json.contains("aeroflyway_curtailment_pareto_v1"));
        let csv = format_curtailment_pareto_csv(&rep);
        assert_eq!(csv.lines().count(), 12);
    }

    #[test]
    fn phenology_mismatch_scales_with_ssp_and_photoperiod_guilds_lag_gdd_guilds() {
        let hist = compute_phenology_mismatch_audit(
            FlywayRegion::EastAtlanticPalearctic,
            Cmip6Scenario::BaselineHistorical,
            0.0,
        );
        let mid = compute_phenology_mismatch_audit(
            FlywayRegion::EastAtlanticPalearctic,
            Cmip6Scenario::Ssp245Intermediate,
            0.0,
        );
        let high = compute_phenology_mismatch_audit(
            FlywayRegion::EastAtlanticPalearctic,
            Cmip6Scenario::Ssp585High,
            0.0,
        );

        assert_eq!(high.schema_version, "aeroflyway_phenology_mismatch_v1");
        assert_eq!(high.guilds.len(), 4);
        assert!(hist.green_wave_advance_days < mid.green_wave_advance_days);
        assert!(mid.green_wave_advance_days < high.green_wave_advance_days);
        assert!(high.mean_breeding_overlap_pct < mid.mean_breeding_overlap_pct);
        assert!(mid.mean_breeding_overlap_pct <= hist.mean_breeding_overlap_pct);

        // Photoperiod-constrained passerines and Arctic shorebirds suffer larger mismatch than GDD-driven butterflies
        let pass = &high.guilds[0];
        let shore = &high.guilds[1];
        let monarch = &high.guilds[3];
        assert!(pass.trophic_mismatch_days > monarch.trophic_mismatch_days);
        assert!(shore.trophic_mismatch_days > pass.trophic_mismatch_days);
        assert!(shore.gaussian_breeding_overlap_pct < monarch.gaussian_breeding_overlap_pct);
        assert!(high.severe_mismatch_guild_count >= 2);

        let json = format_phenology_mismatch_json(&high).expect("serialize phenology json");
        assert!(json.contains("aeroflyway_phenology_mismatch_v1"));
        let csv = format_phenology_mismatch_csv(&high);
        assert_eq!(csv.lines().count(), 5);
        assert!(csv.contains("bird_arctic_shorebird"));
    }

    #[test]
    fn skyglow_mitigation_audit_models_cloud_amplification_and_lights_out_reduction() {
        let clear_unmit = compute_skyglow_mitigation_audit(
            FlywayRegion::AtlanticAmericas,
            0.0,
            0.0,
            1.0,
        );
        let overcast_unmit = compute_skyglow_mitigation_audit(
            FlywayRegion::AtlanticAmericas,
            0.0,
            0.9,
            1.0,
        );
        let overcast_curfew = compute_skyglow_mitigation_audit(
            FlywayRegion::AtlanticAmericas,
            85.0,
            0.9,
            1.0,
        );

        assert_eq!(overcast_curfew.schema_version, "aeroflyway_skyglow_audit_v1");
        assert!(!overcast_curfew.domes.is_empty());
        assert_eq!(overcast_curfew.curfew_sweep.len(), 6);

        // Kyba et al. (2011) cloud amplification raises zenith skyglow brightness
        assert!(overcast_unmit.cloud_amplification_factor > 3.0);
        assert!(overcast_unmit.mean_baseline_radiance_nw > clear_unmit.mean_baseline_radiance_nw * 2.5);

        // 85% BirdCast Lights-Out curfew strongly reduces radiance, entrainment, and collisions
        assert!(overcast_curfew.mean_mitigated_radiance_nw < overcast_unmit.mean_mitigated_radiance_nw * 0.35);
        assert!(overcast_curfew.corridor_avoided_collision_pct > 80.0);
        for w in overcast_curfew.curfew_sweep.windows(2) {
            assert!(w[1].corridor_avoided_collision_pct >= w[0].corridor_avoided_collision_pct);
            assert!(w[1].mean_mitigated_radiance_nw <= w[0].mean_mitigated_radiance_nw);
        }

        // Priority dome is sorted highest baseline collision hazard first
        for w in overcast_curfew.domes.windows(2) {
            assert!(w[0].baseline_collision_index >= w[1].baseline_collision_index);
        }
        assert_eq!(overcast_curfew.priority_dome_city, overcast_curfew.domes[0].city_name);

        let json = format_skyglow_audit_json(&overcast_curfew).expect("serialize skyglow json");
        assert!(json.contains("aeroflyway_skyglow_audit_v1"));
        let csv = format_skyglow_audit_csv(&overcast_curfew);
        assert_eq!(csv.lines().count(), overcast_curfew.domes.len() + 1);
    }
}
