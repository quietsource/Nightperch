//! Critically-damped spring animations driven by the frame clock.
use std::collections::HashMap;
use std::time::Instant;

#[derive(Clone, Copy)]
struct Spring {
    pos: f32,
    vel: f32,
    target: f32,
}

#[derive(Default)]
pub struct Anims {
    m: HashMap<String, Spring>,
    last: Option<Instant>,
}

impl Anims {
    pub fn set(&mut self, k: &str, target: f32) {
        self.m.entry(k.to_string()).and_modify(|s| s.target = target).or_insert(Spring {
            pos: target,
            vel: 0.0,
            target,
        });
    }
    pub fn snap(&mut self, k: &str, pos: f32, target: f32) {
        self.m.insert(k.to_string(), Spring { pos, vel: 0.0, target });
    }
    pub fn has(&self, k: &str) -> bool {
        self.m.contains_key(k)
    }
    pub fn get(&self, k: &str) -> f32 {
        self.m.get(k).map(|s| s.pos).unwrap_or(0.0)
    }
    pub fn active(&self) -> bool {
        self.m.values().any(|s| (s.pos - s.target).abs() > 0.0005 || s.vel.abs() > 0.001)
    }
    pub fn tick(&mut self, now: Instant) {
        let dt = self.last.map(|l| (now - l).as_secs_f32()).unwrap_or(1.0 / 60.0).min(1.0 / 20.0);
        self.last = Some(now);
        let (k, c) = (260.0_f32, 2.0 * 260.0_f32.sqrt() * 0.92); // slightly under-damped: soft settle
        for s in self.m.values_mut() {
            // semi-implicit Euler, sub-stepped for stability
            for _ in 0..4 {
                let h = dt / 4.0;
                let a = k * (s.target - s.pos) - c * s.vel;
                s.vel += a * h;
                s.pos += s.vel * h;
            }
            if (s.pos - s.target).abs() < 0.0005 && s.vel.abs() < 0.001 {
                s.pos = s.target;
                s.vel = 0.0;
            }
        }
    }
    pub fn idle_clock(&mut self) {
        self.last = None;
    }
}
