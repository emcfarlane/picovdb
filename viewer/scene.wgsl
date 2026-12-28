// Draws solids, paint, fog and the ground. Each run adds one sample of light to each pixel.
// All positions are in voxels of the file, so nothing here has a transform.

struct View {
    eye: vec3f,
    spread: f32, // how much wider a pixel gets per voxel of distance
    right: vec3f, // half the picture, at a distance of 1
    radius: f32, // of the ball around the model
    up: vec3f,
    floor: f32, // its height
    forward: vec3f,
    extinction: f32, // of fog with density 1, per voxel
    to_key: vec3f, // the way to the key light
    row: u32, // the first one of the picture to draw
    size: vec2u, // of the picture, in pixels
    show: u32, // see SHOW_LIGHT
    section: u32, // the last one to draw, see SECTION_SURFACE
    grids: vec2u, // the first one to draw, and the one after the last
    colors: u32, // the grid with the red of the fog, before those with its green and blue, or 0 if it has no colors
}

const SHOW_LIGHT = 0u;
const SHOW_LEVELS = 1u; // a color for each level, and lines around its regions
const SHOW_STEPS = 2u; // that the rays of the camera take

// The sections of a frame, in order. To time them, some frames stop early. Those are never shown,
// and return what they found so that the compiler has to keep it.
const SECTION_SURFACE = 0u;
const SECTION_FOG = 1u;
const SECTION_LIGHT = 2u; // the whole frame

@group(0) @binding(0) var<uniform> view: View;
// The light of each pixel, and in the last number how many samples it is the sum of.
@group(0) @binding(1) var<storage, read_write> sums: array<vec4f>;

@group(1) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(1) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(1) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(1) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(1) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(1) @binding(5) var<storage> picovdb_buffer: array<u32>;
@group(1) @binding(6) var picovdb_leaps: texture_3d<u32>;
@group(1) @binding(7) var picovdb_bricks: texture_3d<f32>;
@group(1) @binding(8) var picovdb_sampler: sampler;
@group(1) @binding(9) var picovdb_heights: texture_2d_array<u32>;
@group(1) @binding(10) var picovdb_tops: texture_2d_array<u32>;

// While something moves, a frame is one sample without noise: sharp shadows, and no light that
// needs random rays. A still picture is the mean of many samples.
override IS_MOVING = false;

// Whether the grids are heights. A file with those has nothing else. To ask the grid instead makes all
// other models 3% slower on an Apple GPU.
override IS_GROUND = false;

// The look. Colors are linear.
const BACKGROUND = vec3f(0.584, 0.479, 0.392); // #c9b8a8
const BASE = vec3f(0.791, 0.708, 0.610); // a surface without paint, #e6dbcd
const KEY = vec3f(2.6, 2.3, 1.95);
const KEY_RADIUS = 0.15; // at a distance of 1
const SKY = vec3f(0.5, 0.55, 0.65);
const FOG = 1.5; // Its albedo. Over 1, for the light of all further bounces.
const GRASS = vec3f(0.153, 0.191, 0.065); // #6d7948
const ROCK = vec3f(0.254, 0.231, 0.205); // #8a847d
const SNOW = vec3f(0.799, 0.839, 0.896); // #e7ecf3

const HAZE = vec3f(0.62, 0.72, 0.85); // #cddbed
const ZENITH = vec3f(0.13, 0.27, 0.58); // #658ec8
const SUN = vec3f(30.0, 27.0, 23.0);
const SUN_RADIUS = 0.01; // at a distance of 1. Twice that of the real one, or it would be small.
// The air over the ground, by how high the ground goes: its density halves every HAZE_HALF of that, and
// at the bottom a third of the light passes after HAZE_REACH. For a range of 5 km that is 1.2 km and 100 km.
const HAZE_HALF = 0.25;
const HAZE_REACH = 20.0;

const FAR = 1e7; // also the depth behind a solid
const PI = 3.14159265;

var<private> pixel: vec2u;
var<private> sample_index: u32;
var<private> steps: u32; // of the ray from the camera

// Two numbers from 0 to 1. The next samples fill the gaps between those before. Each use has a
// salt of its own.
fn random(salt: u32) -> vec2f {
    var v = vec3u(pixel, salt) * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z; v.y += v.z * v.x;
    // Each use takes the points in another order, or two of them would always go together.
    return fract(vec2f(v.xy >> vec2u(8u)) / 16777216.0 + f32(sample_index ^ (v.z >> 26u)) * vec2f(0.7548776662, 0.5698402910));
}

fn on_ball(u: vec2f) -> vec3f {
    let z = 1.0 - 2.0 * u.x;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3f(r * cos(2.0 * PI * u.y), r * sin(2.0 * PI * u.y), z);
}

// The light that comes from all around: the sky, and the floor below.
fn light_around(position: vec3f, direction: vec3f) -> vec3f {
    // Little light gets under something that stands on the floor.
    let to_floor = max(position.y - view.floor, 0.0) / max(-direction.y, 1e-3);
    let below = BACKGROUND * mix(0.15, 0.8, to_floor / (to_floor + 0.15 * view.radius));
    return mix(below, SKY, smoothstep(-0.05, 0.05, direction.y));
}

// The first surface that a ray meets in a grid that isn't fog.
fn trace(grid: u32, ray: PicoVDBRay) -> PicoVDBHit {
    if (IS_GROUND) { return picovdbTraceHeights(grid, ray); }
    return picovdbTrace(grid, ray);
}

// How much haze is on the first part of a ray: exp(-depth) of the light passes.
fn haze_depth(ray: PicoVDBRay, distance: f32) -> f32 {
    let low = picovdb_grids[view.grids.x].valueMin;
    let range = max(f32(picovdb_grids[view.grids.x].boundsMax.y + 1) - low, 1.0);
    // The heights of both ends. The density at one is exp(-height). It is the same all over below the ground.
    let unit = HAZE_HALF * range / log(2.0);
    let start = max((ray.origin.y - low) / unit, 0.0);
    let end = max(start + ray.direction.y * distance / unit, 0.0);
    // The mean density on the way. Where both ends are as high, the difference has no digits left.
    let climb = end - start;
    let mean = select((exp(-start) - exp(-end)) / climb, exp(-start) * (1.0 - 0.5 * climb), abs(climb) < 0.01);
    return distance / (HAZE_REACH * range) * mean;
}

// The light of a ray over the ground: the sky, or what is at this distance, behind haze.
fn through_air(ray: PicoVDBRay, distance: f32, light: vec3f) -> vec3f {
    let cos_sun = dot(ray.direction, view.to_key);
    // Haze is brighter around the sun.
    let haze = HAZE + SUN * (0.012 * pow(max(cos_sun, 0.0), 12.0));
    var behind = light;
    if (distance >= FAR) {
        behind = mix(haze, ZENITH, 1.0 - exp(-4.0 * max(ray.direction.y, 0.0)));
        behind += SUN * smoothstep(cos(1.1 * SUN_RADIUS), cos(0.9 * SUN_RADIUS), cos_sun);
        // Below the horizon there is nothing but haze.
        if (ray.direction.y <= 0.0) { return haze; }
    }
    return mix(haze, behind, exp(-haze_depth(ray, distance)));
}

// How much is in the way: exp(-depth) of the light passes.
fn depth_along(position: vec3f, direction: vec3f, width: f32, limit: f32) -> f32 {
    var depth = 0.0;
    for (var grid = view.grids.x; grid < view.grids.y && depth < limit; grid++) {
        if (picovdb_grids[grid].kind == PICOVDB_KIND_DENSITY) {
            // Shadows in fog are soft, so they can read a coarser level.
            depth += view.extinction * picovdbFogDepth(grid, PicoVDBRay(position, 0.0, direction, FAR, max(width, 4.0), 0.0), (limit - depth) / view.extinction);
        } else if (trace(grid, PicoVDBRay(position, 0.0, direction, FAR, width, 0.0)).hit) {
            return FAR;
        }
    }
    return depth;
}

// Henyey-Greenstein: how much light turns by an angle.
fn phase(cos_angle: f32, g: f32) -> f32 {
    return (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * cos_angle, 1.5));
}

// Light bounces many times in fog, and each bounce reaches deeper. Three terms stand for that.
fn through_fog(depth: f32, cos_angle: f32) -> f32 {
    var sum = 0.0;
    var part = 1.0;
    for (var i = 0; i < 3; i++) {
        sum += part * exp(-depth * part) * phase(cos_angle, 0.6 * part);
        part *= 0.5;
    }
    return sum;
}

struct Surface { distance: f32, normal: vec3f, color: vec3f }

fn first_surface(ray: PicoVDBRay) -> Surface {
    var found = Surface(FAR, vec3f(0.0), vec3f(0.0));
    for (var grid = view.grids.x; grid < view.grids.y; grid++) {
        if (picovdb_grids[grid].kind == PICOVDB_KIND_DENSITY) { continue; }
        let hit = trace(grid, ray);
        steps += hit.steps;
        if (!hit.hit || hit.distance >= found.distance) { continue; }
        found.distance = hit.distance;
        if (IS_GROUND) {
            // On a ridge, a smooth normal can turn a little away from the camera. Mirror it back. If it
            // were turned around, it would point into the ground and get no light.
            let normal = normalize(picovdbHeightNormal(ray, hit));
            found.normal = select(normal, reflect(normal, ray.direction), dot(normal, ray.direction) > 0.0);
        } else {
            // Towards the camera, also when it is inside of the solid.
            let normal = normalize(picovdbHitNormal(ray, hit));
            found.normal = faceForward(normal, ray.direction, normal);
        }
        if (view.show == SHOW_LEVELS) {
            found.color = level_color(ray, hit, found.normal);
        } else if (IS_GROUND) {
            found.color = ground_color(grid, ray.origin.y + ray.direction.y * hit.distance, found.normal);
        } else {
            let paint = picovdbHitColor(ray, hit);
            found.color = mix(BASE, paint.rgb, paint.a);
        }
    }
    return found;
}

// Rock where it is steep, or else grass, and snow on the highest parts. A file doesn't say how large a
// voxel is, so how high that is depends on the rest of the ground.
fn ground_color(grid: u32, y: f32, normal: vec3f) -> vec3f {
    let low = picovdb_grids[grid].valueMin;
    let height = (y - low) / (f32(picovdb_grids[grid].boundsMax.y + 1) - low);
    let flat = mix(GRASS, SNOW, smoothstep(0.57, 0.63, height));
    return mix(ROCK, flat, smoothstep(0.73, 0.80, normal.y)); // from 43 to 37 degrees
}

const LEVEL_COLORS = array(vec3f(0.95, 0.35, 0.25), vec3f(0.98, 0.7, 0.25), vec3f(0.45, 0.78, 0.4), vec3f(0.25, 0.6, 0.9), vec3f(0.55, 0.4, 0.85), vec3f(0.8, 0.45, 0.7));

fn color_of_scale(scale: f32) -> vec3f {
    return LEVEL_COLORS[min(firstTrailingBit(u32(scale)), 5u)];
}

fn level_color(ray: PicoVDBRay, hit: PicoVDBHit, normal: vec3f) -> vec3f {
    let size = 128.0 * hit.level.scale;
    let place = (ray.origin + ray.direction * hit.distance) / size;
    let from_side = abs(place - round(place)) * size; // in voxels
    // No line where the surface runs along the side of the region. A tile of heights has no sides along y.
    let is_line = (from_side < vec3f(1.2 * hit.distance * ray.spread)) & (abs(normal) < vec3f(0.9)) & vec3<bool>(true, !IS_GROUND, true);
    return select(color_of_scale(hit.level.scale), vec3f(0.02), any(is_line));
}

struct Fog {
    distance: f32, // where to look up its light
    color_distance: f32, // where to look up its color
    through: f32, // how much of what is behind it shows
    scale: f32, // of its level there
}

// The fog up to a distance. In a still picture, each sample picks one place where the light turns,
// so all or nothing gets through. While something moves, it is the mean of all places. That can be
// between two clouds, so the color is from the place that shows most. To show the steps, a ray
// always goes all the way.
fn fog_before(ray: PicoVDBRay, distance: f32) -> Fog {
    var found = Fog(distance, distance, 1.0, 1.0);
    var mean = 0.0;
    var most = 0.0;
    for (var grid = view.grids.x; grid < view.grids.y; grid++) {
        if (picovdb_grids[grid].kind != PICOVDB_KIND_DENSITY) { continue; }
        // The ray ends once only this much light is left: 1%, or a random share if it turns.
        let turns = !IS_MOVING && view.show != SHOW_STEPS;
        let least = select(0.01, mix(0.01, 1.0, random(16u + grid).x), turns);
        var part = ray;
        part.tmax = found.distance;
        var fog = picovdbFogStart(grid, part);
        var through = 1.0;
        while (through > least && picovdbFogNext(&fog)) {
            for (var i = 0u; i < fog.sample_count; i++) {
                let start = fog.start + f32(i) * fog.step_size;
                let density = picovdbFogDensity(&fog, start + 0.5 * fog.step_size) * view.extinction;
                let after = through * exp(-density * fog.step_size);
                if (turns && after <= least) {
                    let place = start + log(through / least) / density;
                    found = Fog(place, place, 0.0, fog.level.scale);
                    through = 0.0;
                    break;
                }
                if (IS_MOVING && after < through) { found.scale = fog.level.scale; }
                mean += found.through * (through - after) * (start + 0.5 * fog.step_size);
                // A slot with the same density all over is one long step, and shows most where it starts.
                let shown = found.through * through * density;
                if (IS_MOVING && shown > most) {
                    most = shown;
                    found.color_distance = start + 0.5 * min(fog.step_size, fog.level.scale);
                }
                through = after;
            }
        }
        if (IS_MOVING) { found.through *= through; }
        steps += fog.steps;
    }
    if (IS_MOVING && found.through < 1.0) { found.distance = mean / (1.0 - found.through); }
    return found;
}

// The color of the fog at a distance, or white if it has no colors.
fn fog_color(ray: PicoVDBRay, distance: f32) -> vec3f {
    if (view.colors == 0u) { return vec3f(1.0); }
    var color: vec3f;
    var part = ray;
    part.tmin = distance;
    for (var i = 0u; i < 3u; i++) {
        var fog = picovdbFogStart(view.colors + i, part);
        while (fog.end <= distance && picovdbFogNext(&fog)) {}
        color[i] = picovdbFogDensity(&fog, distance);
    }
    return color;
}

fn fog_light(ray: PicoVDBRay, distance: f32, to_key: vec3f) -> vec3f {
    let depth = depth_along(ray.origin + ray.direction * distance, to_key, distance * ray.spread, 12.0);
    let key = through_fog(depth, dot(ray.direction, to_key));
    // The key light is high, so its depth stands for that of the sky too. Some comes in from the sides.
    let sky = max(exp(-0.25 * min(depth, 12.0)), 0.25);
    return FOG * (KEY * key + mix(BACKGROUND, SKY, 0.6) * sky);
}

fn surface_light(ray: PicoVDBRay, surface: Surface, to_floor: f32, to_key: vec3f) -> vec3f {
    let is_floor = to_floor < surface.distance;
    let distance = min(surface.distance, to_floor);
    if (distance >= FAR) { return BACKGROUND; }

    let width = distance * ray.spread;
    let normal = select(surface.normal, vec3f(0.0, 1.0, 0.0), is_floor);
    var start = ray.origin + ray.direction * distance + normal * max(0.01, width);
    // Where two levels of the ground meet is a step. The normal alone could lead into it, but the way
    // back to the camera is free. A ray that starts below the ground hits at once.
    if (IS_GROUND) { start = ray.origin + ray.direction * distance + (normal - ray.direction) * max(0.05, width); }
    let any_way = on_ball(random(2u));
    let to_sky = normalize(normal + any_way * 0.999); // more of them near the normal
    var key = KEY / PI * max(dot(normal, to_key), 0.0);
    if (any(key > vec3f(0.0))) { key *= exp(-depth_along(start, to_key, width, 5.0)); }
    if (is_floor) {
        // The floor only shows how much of its light is missing, so it has no end that shows.
        var sky = 1.0;
        if (!IS_MOVING) { sky = exp(-depth_along(start, to_sky, width, 5.0)); }
        return BACKGROUND * (key + SKY * sky) / (KEY / PI * view.to_key.y + SKY);
    }
    // Grass and rock don't shine.
    let gloss = select(1.0, 0.0, IS_GROUND);
    let half_way = normalize(to_key - ray.direction);
    let light = key * (surface.color + gloss * 0.5 * pow(max(dot(normal, half_way), 0.0), 90.0));
    if (IS_MOVING) { return light + surface.color * mix(BACKGROUND * 0.4, SKY * 0.8, 0.5 + 0.5 * normal.y); }
    // Some of the light is a reflection, more of it at a flat angle. A quarter of the samples look for it.
    let shine = gloss * (0.04 + 0.6 * pow(1.0 - max(dot(normal, -ray.direction), 0.0), 5.0));
    let share = gloss * 0.25;
    let is_reflection = random(3u).x < share;
    let way = select(to_sky, normalize(reflect(ray.direction, normal) + 0.15 * any_way), is_reflection);
    let color = select(surface.color * (1.0 - shine) / (1.0 - share), vec3f(shine / 0.25), is_reflection);
    // Other parts of the model send back some light too.
    return light + color * mix(surface.color * 0.15, light_around(start, way), exp(-depth_along(start, way, width, 5.0)));
}

// How far the floor is along a ray, or FAR if it doesn't show. From below it never does, or it
// would hide the model.
fn floor_distance(ray: PicoVDBRay) -> f32 {
    let distance = (view.floor - ray.origin.y) / ray.direction.y;
    return select(FAR, distance, ray.direction.y < 0.0 && distance > 0.0 && distance < FAR);
}

// The color for SHOW_STEPS: black, then red, yellow and white at 128 steps.
fn color_of_steps() -> vec3f {
    return clamp(f32(steps) / 128.0 * 3.0 - vec3f(0.0, 1.0, 2.0), vec3f(0.0), vec3f(1.0));
}

fn light_of(ray: PicoVDBRay) -> vec3f {
    let surface = first_surface(ray);
    if (view.section == SECTION_SURFACE) { return surface.color + surface.normal * surface.distance; }
    let to_floor = floor_distance(ray);
    let fog = fog_before(ray, min(surface.distance, to_floor));
    if (view.section == SECTION_FOG) { return surface.color + surface.normal * fog.distance + fog.through; }
    if (view.show == SHOW_STEPS) { return color_of_steps(); }
    let key_radius = select(KEY_RADIUS, SUN_RADIUS, IS_GROUND);
    let to_key = normalize(view.to_key + select(key_radius, 0.0, IS_MOVING) * on_ball(random(1u)));
    var light = vec3f(0.0);
    if (fog.through > 0.0) { light = fog.through * surface_light(ray, surface, to_floor, to_key); }
    // The colors of the levels stay as they are.
    if (IS_GROUND && (view.show == SHOW_LIGHT || surface.distance >= FAR)) { light = through_air(ray, surface.distance, light); }
    if (fog.through < 1.0) {
        var color = color_of_scale(fog.scale);
        if (view.show != SHOW_LEVELS) { color = fog_color(ray, fog.color_distance); }
        light += (1.0 - fog.through) * color * fog_light(ray, fog.distance, to_key);
    }
    return light;
}

// Makes the ray from the camera for the next sample of the pixel. Set pixel first. This also sets
// sample_index, which random reads.
fn next_ray() -> PicoVDBRay {
    // How many samples the pixel has already.
    sample_index = select(u32(sums[pixel.y * view.size.x + pixel.x].a), 0u, IS_MOVING);
    let at = (vec2f(pixel) + select(random(0u), vec2f(0.5), IS_MOVING)) / vec2f(view.size) * 2.0 - 1.0;
    return PicoVDBRay(view.eye, 0.0, normalize(view.forward + at.x * view.right - at.y * view.up), FAR, 0.0, view.spread);
}

// Adds light to the pixel. While something moves, it replaces what was there.
fn add_sample(light: vec3f) {
    let index = pixel.y * view.size.x + pixel.x;
    sums[index] = select(sums[index], vec4f(0.0), IS_MOVING) + vec4f(light, 1.0);
}

@compute @workgroup_size(8, 8)
fn draw(@builtin(global_invocation_id) id: vec3u) {
    pixel = id.xy + vec2u(0u, view.row);
    if (any(pixel >= view.size)) { return; }
    add_sample(light_of(next_ray()));
}

@vertex
fn corner(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    // One triangle that covers all of the picture.
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Colors stay as they are up to 0.8. What is brighter is bent to stay below 1, after Khronos PBR
// Neutral.
fn tone(color: vec3f) -> vec3f {
    let peak = max(color.r, max(color.g, color.b));
    if (peak < 0.8) { return color; }
    let bent = 1.0 - 0.04 / (peak - 0.6);
    return mix(vec3f(bent), color * bent / peak, 1.0 / (0.15 * (peak - bent) + 1.0));
}

@fragment
fn show(@builtin(position) position: vec4f) -> @location(0) vec4f {
    pixel = vec2u(position.xy);
    let sum = sums[pixel.y * view.size.x + pixel.x];
    let color = tone(sum.rgb / sum.a);
    let srgb = select(1.055 * pow(color, vec3f(1.0 / 2.4)) - 0.055, color * 12.92, color <= vec3f(0.0031308));
    // Half a step of noise hides the bands of 8 bits.
    return vec4f(srgb + (random(0u).x - 0.5) / 255.0, 1.0);
}
