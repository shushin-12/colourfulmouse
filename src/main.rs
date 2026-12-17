use macroquad::prelude::*;
use macroquad::rand::gen_range;

const FW: usize = 192;
const FH: usize = 108;
const POP_THRESHOLD: f32 = 0.38;

fn window_conf() -> Conf {
    Conf {
        window_title: "Fluid Orbs".to_owned(),
        fullscreen: true,
        ..Default::default()
    }
}

fn hsv_to_rgb01(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor() as i32;
    let f = h - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));

    match i.rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

#[inline]
fn idx(x: usize, y: usize) -> usize {
    y * FW + x
}

fn sample_brightness(lum: &[f32], x: f32, y: f32, view_w: f32, view_h: f32) -> f32 {
    let fx = ((x * (FW - 1) as f32) / view_w.max(1.0))
        .round()
        .clamp(0.0, (FW - 1) as f32) as usize;
    let fy = ((y * (FH - 1) as f32) / view_h.max(1.0))
        .round()
        .clamp(0.0, (FH - 1) as f32) as usize;
    lum[idx(fx, fy)]
}

fn advect_scalar(field: &[f32], vx: &[f32], vy: &[f32], dt: f32, out: &mut [f32]) {
    let max_x = (FW - 1) as f32 - 0.001;
    let max_y = (FH - 1) as f32 - 0.001;

    for y in 0..FH {
        for x in 0..FW {
            let i = idx(x, y);
            let sx = (x as f32 - vx[i] * dt).clamp(0.0, max_x);
            let sy = (y as f32 - vy[i] * dt).clamp(0.0, max_y);

            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(FW - 1);
            let y1 = (y0 + 1).min(FH - 1);

            let tx = sx - x0 as f32;
            let ty = sy - y0 as f32;

            let top = field[idx(x0, y0)] * (1.0 - tx) + field[idx(x1, y0)] * tx;
            let bot = field[idx(x0, y1)] * (1.0 - tx) + field[idx(x1, y1)] * tx;
            out[i] = top * (1.0 - ty) + bot * ty;
        }
    }
}

fn advect_dye(dye: &[f32], vx: &[f32], vy: &[f32], dt: f32, out: &mut [f32]) {
    let max_x = (FW - 1) as f32 - 0.001;
    let max_y = (FH - 1) as f32 - 0.001;

    for y in 0..FH {
        for x in 0..FW {
            let i = idx(x, y);
            let sx = (x as f32 - vx[i] * dt).clamp(0.0, max_x);
            let sy = (y as f32 - vy[i] * dt).clamp(0.0, max_y);

            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(FW - 1);
            let y1 = (y0 + 1).min(FH - 1);

            let tx = sx - x0 as f32;
            let ty = sy - y0 as f32;

            let i00 = idx(x0, y0) * 3;
            let i10 = idx(x1, y0) * 3;
            let i01 = idx(x0, y1) * 3;
            let i11 = idx(x1, y1) * 3;
            let io = i * 3;

            for c in 0..3 {
                let top = dye[i00 + c] * (1.0 - tx) + dye[i10 + c] * tx;
                let bot = dye[i01 + c] * (1.0 - tx) + dye[i11 + c] * tx;
                out[io + c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
}

fn diffuse_dye(dye: &[f32], factor: f32, out: &mut [f32]) {
    let keep = 1.0 - factor;
    let w = factor * 0.25;
    for y in 0..FH {
        let yn = (y + FH - 1) % FH;
        let ys = (y + 1) % FH;
        for x in 0..FW {
            let xw = (x + FW - 1) % FW;
            let xe = (x + 1) % FW;
            let io = idx(x, y) * 3;
            let in_i = idx(x, yn) * 3;
            let is_i = idx(x, ys) * 3;
            let iw_i = idx(xw, y) * 3;
            let ie_i = idx(xe, y) * 3;
            for c in 0..3 {
                let avg = dye[in_i + c] + dye[is_i + c] + dye[iw_i + c] + dye[ie_i + c];
                out[io + c] = dye[io + c] * keep + avg * w;
            }
        }
    }
}

fn project_velocity(
    vx: &mut [f32],
    vy: &mut [f32],
    p: &mut [f32],
    p_next: &mut [f32],
    iterations: usize,
) {
    p.fill(0.0);
    p_next.fill(0.0);

    for _ in 0..iterations {
        for y in 0..FH {
            let yn = (y + FH - 1) % FH;
            let ys = (y + 1) % FH;
            for x in 0..FW {
                let xw = (x + FW - 1) % FW;
                let xe = (x + 1) % FW;
                let i = idx(x, y);
                let div = -0.5
                    * ((vx[idx(xe, y)] - vx[idx(xw, y)]) + (vy[idx(x, ys)] - vy[idx(x, yn)]));
                p_next[i] =
                    0.25 * (div + p[idx(xw, y)] + p[idx(xe, y)] + p[idx(x, yn)] + p[idx(x, ys)]);
            }
        }
        p.copy_from_slice(p_next);
    }

    for y in 0..FH {
        let yn = (y + FH - 1) % FH;
        let ys = (y + 1) % FH;
        for x in 0..FW {
            let xw = (x + FW - 1) % FW;
            let xe = (x + 1) % FW;
            let i = idx(x, y);
            vx[i] -= 0.5 * (p[idx(xe, y)] - p[idx(xw, y)]);
            vy[i] -= 0.5 * (p[idx(x, ys)] - p[idx(x, yn)]);
        }
    }

    for x in 0..FW {
        vx[idx(x, 0)] = 0.0;
        vx[idx(x, FH - 1)] = 0.0;
        vy[idx(x, 0)] = 0.0;
        vy[idx(x, FH - 1)] = 0.0;
    }
    for y in 0..FH {
        vx[idx(0, y)] = 0.0;
        vx[idx(FW - 1, y)] = 0.0;
        vy[idx(0, y)] = 0.0;
        vy[idx(FW - 1, y)] = 0.0;
    }
}

#[allow(clippy::too_many_arguments)]
fn inject_splat(
    vx: &mut [f32],
    vy: &mut [f32],
    dye: &mut [f32],
    cx: f32,
    cy: f32,
    force_x: f32,
    force_y: f32,
    color: [f32; 3],
    scale: f32,
    dye_strength: f32,
    vel_strength: f32,
    view_w: f32,
    view_h: f32,
) {
    let rad = 14i32;
    let sigma_sq = 2.0 * 5.2 * 5.2;
    let fx = ((cx * (FW - 1) as f32) / view_w.max(1.0)).round() as i32;
    let fy = ((cy * (FH - 1) as f32) / view_h.max(1.0)).round() as i32;

    let x0 = (fx - rad).max(0);
    let x1 = (fx + rad + 1).min(FW as i32);
    let y0 = (fy - rad).max(0);
    let y1 = (fy + rad + 1).min(FH as i32);

    for py in y0..y1 {
        let dy = (py - fy) as f32;
        for px in x0..x1 {
            let dx = (px - fx) as f32;
            let mask = (-(dx * dx + dy * dy) / sigma_sq).exp() * scale;
            let i = idx(px as usize, py as usize);
            vx[i] += force_x * vel_strength * mask;
            vy[i] += force_y * vel_strength * mask;
            let di = i * 3;
            dye[di] += mask * color[0] * dye_strength;
            dye[di + 1] += mask * color[1] * dye_strength;
            dye[di + 2] += mask * color[2] * dye_strength;
        }
    }
}

struct Orb {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    base_radius: f32,
    hue: f32,
    hue_speed: f32,
    phase: f32,
    life: i32,
}

impl Orb {
    fn new(lum: Option<&[f32]>, view_w: f32, view_h: f32) -> Self {
        let margin = 120.0;
        let max_x = (view_w - margin).max(margin + 1.0);
        let max_y = (view_h - margin).max(margin + 1.0);
        let mut best_x = gen_range(margin, max_x);
        let mut best_y = gen_range(margin, max_y);
        let mut best_lum = 999.0;

        if let Some(grid) = lum {
            for _ in 0..16 {
                let tx = gen_range(margin, max_x);
                let ty = gen_range(margin, max_y);
                let tlum = sample_brightness(grid, tx, ty, view_w, view_h);
                if tlum < best_lum {
                    best_x = tx;
                    best_y = ty;
                    best_lum = tlum;
                }
                if tlum < 0.05 {
                    break;
                }
            }
        }

        let ang = gen_range(0.0, std::f32::consts::TAU);
        let spd = gen_range(0.6, 1.2);

        Self {
            x: best_x,
            y: best_y,
            vx: ang.cos() * spd,
            vy: ang.sin() * spd,
            base_radius: gen_range(24.0, 35.0),
            hue: gen_range(0.0, 1.0),
            hue_speed: gen_range(0.012, 0.026),
            phase: gen_range(0.0, std::f32::consts::TAU),
            life: 480,
        }
    }

    fn update(&mut self, lum: &[f32], view_w: f32, view_h: f32) -> f32 {
        self.hue = (self.hue + self.hue_speed).rem_euclid(1.0);
        self.phase += 0.05;

        let probe_dist = 75.0;
        let mut push_x = 0.0;
        let mut push_y = 0.0;

        for i in 0..8 {
            let a = (i as f32 / 8.0) * std::f32::consts::TAU;
            let dx = a.cos();
            let dy = a.sin();
            let val = sample_brightness(
                lum,
                self.x + dx * probe_dist,
                self.y + dy * probe_dist,
                view_w,
                view_h,
            );
            let weight = val * 0.22 - (1.0 - val.min(1.0)) * 0.045;
            push_x -= dx * weight;
            push_y -= dy * weight
        }

        self.vx = (self.vx + push_x) * 0.96;
        self.vy = (self.vy + push_y) * 0.96;

        let spd = self.vx.hypot(self.vy);
        let max_spd = 2.4;
        if spd > max_spd {
            self.vx = (self.vx / spd) * max_spd;
            self.vy = (self.vy / spd) * max_spd;
        }

        self.x += self.vx;
        self.y += self.vy;

        let margin = 90.0;
        if self.x < margin {
            self.x = margin;
            self.vx = self.vx.abs();
        } else if self.x > view_w - margin {
            self.x = (view_w - margin).max(margin);
            self.vx = -self.vx.abs();
        }

        if self.y < margin {
            self.y = margin;
            self.vy = self.vy.abs();
        } else if self.y > view_h - margin {
            self.y = (view_h - margin).max(margin);
            self.vy = -self.vy.abs();
        }

        self.life -= 1;
        sample_brightness(lum, self.x, self.y, view_w, view_h)
    }

    fn stamp_into_grid(&self, grid: &mut [f32], tick: u64, danger_t: f32, cell_w: f32, cell_h: f32) {
        let pulse = (tick as f32 * 0.09 + self.phase).sin() * 3.5 + danger_t * 5.0;
        let r_px = (self.base_radius + pulse).max(12.0);

        let cx = self.x / cell_w.max(0.001);
        let cy = self.y / cell_h.max(0.001);
        let r_grid = (r_px / cell_w.max(0.001)).max(1.5);
        let glow_r = r_grid * 2.1;

        let pad = glow_r.ceil() as i32 + 1;
        let ix = cx.round() as i32;
        let iy = cy.round() as i32;

        let x0 = (ix - pad).max(0);
        let x1 = (ix + pad + 1).min(FW as i32);
        let y0 = (iy - pad).max(0);
        let y1 = (iy + pad + 1).min(FH as i32);

        let [cr, cg, cb] = hsv_to_rgb01(self.hue, 0.94, 1.0);

        for py in y0..y1 {
            let sub_y = py as f32 - cy;
            for px in x0..x1 {
                let sub_x = px as f32 - cx;
                let dist = sub_x.hypot(sub_y);
                let glow = if dist < glow_r {
                    ((1.0 - dist / glow_r).powf(2.2)) * (0.55 + danger_t * 0.25)
                } else {
                    0.0
                };
                let core = if dist <= r_grid { 0.85 } else { 0.0 };
                let inner = if dist <= r_grid * 0.65 { 0.45 } else { 0.0 };
                let amt = (glow + core + inner).clamp(0.0, 1.3);

                let di = idx(px as usize, py as usize) * 3;
                grid[di] += amt * cr;
                grid[di + 1] += amt * cg;
                grid[di + 2] += amt * cb;
            }
        }
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    let n_cells = FW * FH;
    let mut vx = vec![0.0f32; n_cells];
    let mut vy = vec![0.0f32; n_cells];
    let mut vx_next = vec![0.0f32; n_cells];
    let mut vy_next = vec![0.0f32; n_cells];
    let mut p = vec![0.0f32; n_cells];
    let mut p_next = vec![0.0f32; n_cells];

    let mut dye = vec![0.0f32; n_cells * 3];
    let mut dye_next = vec![0.0f32; n_cells * 3];
    let mut bloom_mid = vec![0.0f32; n_cells * 3];
    let mut bloom_wide = vec![0.0f32; n_cells * 3];
    let mut raw = vec![0.0f32; n_cells * 3];
    let mut lum = vec![0.0f32; n_cells];

    let init_w = screen_width().max(1.0);
    let init_h = screen_height().max(1.0);
    let mut orbs: Vec<Orb> = (0..5).map(|_| Orb::new(None, init_w, init_h)).collect();
    let mut hue = 0.0f32;
    let mut score = 0u32;
    let (mut prev_x, mut prev_y) = mouse_position();
    let mut tick = 0u64;

    let mut img = Image::gen_image_color(FW as u16, FH as u16, BLACK);
    let texture = Texture2D::from_image(&img);
    texture.set_filter(FilterMode::Nearest);

    loop {
        if is_key_pressed(KeyCode::Escape) {
            break;
        }

        tick += 1;
        let view_w = screen_width().max(1.0);
        let view_h = screen_height().max(1.0);
        let cell_w = view_w / FW as f32;
        let cell_h = view_h / FH as f32;

        let (mx, my) = mouse_position();

        if is_mouse_button_pressed(MouseButton::Left) {
            hue = (hue + 0.25).rem_euclid(1.0);
            for i in 0..12 {
                let ang = (i as f32 / 12.0) * std::f32::consts::TAU;
                inject_splat(
                    &mut vx,
                    &mut vy,
                    &mut dye,
                    mx,
                    my,
                    ang.cos() * 24.0,
                    ang.sin() * 24.0,
                    hsv_to_rgb01(hue + i as f32 * 0.085, 1.0, 1.0),
                    1.25,
                    1.35,
                    0.65,
                    view_w,
                    view_h,
                );
            }
        }

        let dx = mx - prev_x;
        let dy = my - prev_y;
        let dist = dx.hypot(dy);
        if dist > 0.5 {
            let steps = ((dist / 28.0) as usize).clamp(1, 24);
            let fdx = (dx / steps as f32) * (FW as f32 / view_w) * 2.2;
            let fdy = (dy / steps as f32) * (FH as f32 / view_h) * 2.2;
            for s in 1..=steps {
                let t = s as f32 / steps as f32;
                let sx = prev_x + dx * t;
                let sy = prev_y + dy * t;
                hue = (hue + 0.012).rem_euclid(1.0);
                let curr_color = hsv_to_rgb01(hue, 1.0, 1.0);
                inject_splat(
                    &mut vx,
                    &mut vy,
                    &mut dye,
                    sx,
                    sy,
                    fdx,
                    fdy,
                    curr_color,
                    1.0,
                    1.15,
                    0.55,
                    view_w,
                    view_h,
                );
            }
        }
        prev_x = mx;
        prev_y = my;

        advect_scalar(&vx, &vx, &vy, 0.35, &mut vx_next);
        advect_scalar(&vy, &vx, &vy, 0.35, &mut vy_next);
        std::mem::swap(&mut vx, &mut vx_next);
        std::mem::swap(&mut vy, &mut vy_next);

        project_velocity(&mut vx, &mut vy, &mut p, &mut p_next, 5);

        for v in &mut vx {
            *v *= 0.985;
        }
        for v in &mut vy {
            *v *= 0.985;
        }

        advect_dye(&dye, &vx, &vy, 0.45, &mut dye_next);
        std::mem::swap(&mut dye, &mut dye_next);

        diffuse_dye(&dye, 0.14, &mut dye_next);
        std::mem::swap(&mut dye, &mut dye_next);

        for d in &mut dye {
            *d = (*d * 0.968).clamp(0.0, 1.0);
        }

        for i in 0..n_cells {
            let di = i * 3;
            lum[i] = dye[di].max(dye[di + 1]).max(dye[di + 2]);
        }

        diffuse_dye(&dye, 0.45, &mut bloom_mid);
        diffuse_dye(&bloom_mid, 0.55, &mut bloom_wide);

        for i in 0..(n_cells * 3) {
            raw[i] = dye[i] * 0.95 + bloom_mid[i] * 0.9 + bloom_wide[i] * 0.75;
        }

        let mut i = 0;
        while i < orbs.len() {
            let local_lum = orbs[i].update(&lum, view_w, view_h);
            let danger_t = (local_lum / POP_THRESHOLD).clamp(0.0, 1.0);
            orbs[i].stamp_into_grid(&mut raw, tick, danger_t, cell_w, cell_h);

            if local_lum >= POP_THRESHOLD {
                score += 1;
                let ox = orbs[i].x;
                let oy = orbs[i].y;
                let orb_rgb = hsv_to_rgb01(orbs[i].hue, 1.0, 1.0);
                for k in 0..10 {
                    let ang = (k as f32 / 10.0) * std::f32::consts::TAU;
                    inject_splat(
                        &mut vx,
                        &mut vy,
                        &mut dye,
                        ox,
                        oy,
                        ang.cos() * 20.0,
                        ang.sin() * 20.0,
                        orb_rgb,
                        1.15,
                        1.35,
                        0.55,
                        view_w,
                        view_h,
                    );
                }
                orbs.remove(i);
                orbs.push(Orb::new(Some(&lum), view_w, view_h));
            } else if orbs[i].life <= 0 {
                orbs.remove(i);
                orbs.push(Orb::new(Some(&lum), view_w, view_h));
            } else {
                i += 1;
            }
        }

        for py in 0..FH {
            for px in 0..FW {
                let di = idx(px, py) * 3;
                let r = (1.0 - (-raw[di] * 1.35).exp()).clamp(0.0, 1.0).powf(1.12);
                let g = (1.0 - (-raw[di + 1] * 1.35).exp()).clamp(0.0, 1.0).powf(1.12);
                let b = (1.0 - (-raw[di + 2] * 1.35).exp()).clamp(0.0, 1.0).powf(1.12);
                img.set_pixel(px as u32, py as u32, Color::new(r, g, b, 1.0));
            }
        }

        texture.update(&img);

        clear_background(BLACK);
        draw_texture_ex(
            &texture,
            0.0,
            0.0,
            WHITE,
            DrawTextureParams {
                dest_size: Some(vec2(view_w, view_h)),
                ..Default::default()
            },
        );

        draw_text(
            &score.to_string(),
            28.0,
            42.0,
            32.0,
            Color::new(0.82, 0.84, 0.88, 1.0),
        );

        next_frame().await;
    }
}