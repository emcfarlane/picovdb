// Draws a frame of a sequence as fire and smoke at night. It goes after scene.wgsl, whose view,
// grids, random numbers and tones it shares. First three kernels work out the light in the smoke.
// The rays of the camera then only look it up.

struct Look {
    origin: vec3f, // the corner of the box around all frames, which is half a voxel before the first one
    glow: f32, // of the hottest flame, per voxel
    size: vec3f, // of the box
    flame: f32, // what makes the largest value of a flame 1, or 0 if there are none
}

// A part of the fire as one light.
struct Light {
    color: vec3f, // all light that it gives off
    size: f32, // the square of how far its flames are from the middle
    position: vec3f, // from the corner of the box
}

@group(1) @binding(9) var<uniform> look: Look;
// A texel for each 4³ voxels: the light that they give off, and how much of what passes gets lost.
@group(1) @binding(10) var cells: texture_3d<f32>;
@group(1) @binding(11) var<storage> lights: array<Light, LIGHTS + FEW_LIGHTS>;
@group(1) @binding(12) var lit: texture_3d<f32>; // the light that comes to the same voxels
@group(1) @binding(13) var new_cells: texture_storage_3d<rgba16float, write>;
@group(1) @binding(14) var<storage, read_write> new_lights: array<Light, LIGHTS + FEW_LIGHTS>;
@group(1) @binding(15) var new_lit: texture_storage_3d<rgba16float, write>;

const CELL = 4.0;
// How many lights there are along each side of the box. After them come the same with half as many
// along each side, which are enough for the floor.
const LIGHT_GRID = vec3u(4u, 8u, 4u);
const LIGHTS = 128u;
const FEW_LIGHTS = 16u;

const NIGHT = vec3f(0.004, 0.005, 0.009); // the backdrop
const MOON = vec3f(0.20, 0.26, 0.40);
const SMOKE = 0.55; // its albedo

// The color of a black body, whose red is 1 at 1900 K.
fn black_body(kelvin: f32) -> vec3f {
    return vec3f(1.66e5, 3.87e5, 7.58e5) / (exp(vec3f(22838.0, 27045.0, 30942.0) / kelvin) - 1.0);
}

// The light that a voxel gives off, and in alpha how much it takes from what passes.
fn burning(smoke: f32, flame: f32) -> vec4f {
    let heat = saturate((flame * look.flame - 0.03) / 0.97);
    return vec4f(look.glow * pow(heat, 1.5) * black_body(mix(1300.0, 2100.0, heat)), smoke * view.extinction);
}

// A march through the smoke and the flames at once, like that of the library through one grid. The
// first grid of a frame is smoke, and the second is flames. A part here is what one of each share.
struct Fire {
    start: f32,
    end: f32,
    count: u32, // the samples to take
    step: f32,
    ends: vec2f, // of the parts of the two
    smoke: PicoVDBFog,
    flame: PicoVDBFog,
}

// Where the next part ends after the last one.
const NEVER = 1e30;

fn fire_start(ray: PicoVDBRay) -> Fire {
    var fire: Fire;
    fire.smoke = picovdbFogStart(0u, ray);
    fire.ends = vec2f(fire.smoke.end, NEVER); // of the way to the bounds of each
    if (look.flame > 0.0) {
        fire.flame = picovdbFogStart(1u, ray);
        fire.ends.y = fire.flame.end;
    }
    fire.end = min(fire.ends.x, fire.ends.y);
    return fire;
}

// Goes on to the next part of the ray. False at its end.
fn fire_next(fire: ptr<function, Fire>) -> bool {
    let start = (*fire).end;
    var ends = (*fire).ends;
    if (ends.x <= start) {
        var fog = (*fire).smoke;
        let is_more = picovdbFogNext(&fog);
        ends.x = select(NEVER, fog.end, is_more);
        (*fire).smoke = fog;
    }
    if (ends.y <= start) {
        var fog = (*fire).flame;
        let is_more = picovdbFogNext(&fog);
        ends.y = select(NEVER, fog.end, is_more);
        (*fire).flame = fog;
    }
    let end = min(ends.x, ends.y);
    (*fire).ends = ends;
    (*fire).start = start;
    (*fire).end = end;
    (*fire).count = 0u;
    // As many samples as the one that needs more, and at least one in each cell of the light.
    let has_fog = vec2<bool>((*fire).smoke.count > 0u, (*fire).flame.count > 0u);
    if (any(has_fog)) {
        let steps = select(vec2f(CELL), vec2f((*fire).smoke.step, (*fire).flame.step), has_fog);
        let count = max(1.0, ceil((end - start) / min(CELL, min(steps.x, steps.y)) - 0.01));
        (*fire).count = u32(count);
        (*fire).step = (end - start) / count;
    }
    return end < NEVER;
}

// What burns in the middle of a sample.
fn fire_at(fire: ptr<function, Fire>, t: f32) -> vec4f {
    var smoke = (*fire).smoke;
    var flame = (*fire).flame;
    return burning(picovdbFogDensity(&smoke, t), picovdbFogDensity(&flame, t));
}

@compute @workgroup_size(4, 4, 4)
fn make_cells(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= textureDimensions(new_cells))) { return; }
    var sum = vec4f(0.0);
    // Each ray is between 4 rows of voxels, so the 4 of them take the mean of all 64.
    for (var i = 0u; i < 4u; i++) {
        let place = vec3f(id) * CELL + vec3f(0.0, 1.0, 1.0) + 2.0 * vec3f(0.0, f32(i & 1u), f32(i >> 1u));
        var fire = fire_start(PicoVDBRay(look.origin + place, 0.0, vec3f(1.0, 0.0, 0.0), CELL, 0.0, 0.0));
        while (fire_next(&fire)) {
            for (var i = 0u; i < fire.count; i++) { sum += fire_at(&fire, fire.start + (f32(i) + 0.5) * fire.step) * fire.step; }
        }
    }
    textureStore(new_cells, id, sum / (4.0 * CELL));
}

@compute @workgroup_size(1)
fn make_lights(@builtin(workgroup_id) group: vec3u) {
    let is_few = group.x >= LIGHTS;
    let index = group.x - select(0u, LIGHTS, is_few);
    let grid = select(LIGHT_GRID, LIGHT_GRID / 2u, is_few);
    let cell = vec3u(index % grid.x, (index / grid.x) % grid.y, index / (grid.x * grid.y));
    let size = textureDimensions(cells);
    let first = cell * size / grid;
    let end = (cell + 1u) * size / grid;
    var color = vec3f(0.0);
    var place = vec4f(0.0); // the sums of the positions and of their squares, by light
    for (var x = first.x; x < end.x; x++) {
        for (var y = first.y; y < end.y; y++) {
            for (var z = first.z; z < end.z; z++) {
                let light = textureLoad(cells, vec3u(x, y, z), 0).rgb;
                let position = (vec3f(vec3u(x, y, z)) + 0.5) * CELL;
                color += light;
                place += vec4f(position, dot(position, position)) * light.r;
            }
        }
    }
    place /= max(color.r, 1e-9);
    new_lights[group.x] = Light(color * CELL * CELL * CELL, max(place.w - dot(place.xyz, place.xyz), 0.0) + CELL * CELL, place.xyz);
}

// How much smoke is on a way, from a few samples. Both ends are in voxels from the corner of the box.
fn smoke_between(start: vec3f, end: vec3f, count: i32) -> f32 {
    var sum = 0.0;
    for (var i = 0; i < count; i++) {
        sum += textureSampleLevel(cells, picovdb_sampler, mix(start, end, (f32(i) + 0.5) / f32(count)) / look.size, 0.0).a;
    }
    return sum * distance(start, end) / f32(count);
}

@compute @workgroup_size(4, 4, 4)
fn make_lit(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= textureDimensions(new_lit))) { return; }
    let position = (vec3f(id) + 0.5) * CELL;
    // Where the way to the moon leaves the box.
    let sides = max(-position / view.to_key, (look.size - position) / view.to_key);
    let to_end = min(sides.x, min(sides.y, sides.z));
    var light = MOON * (0.25 + exp(-smoke_between(position, position + view.to_key * to_end, i32(ceil(to_end / CELL)))));
    for (var i = 0u; i < LIGHTS; i++) {
        let other = lights[i];
        if (other.color.r == 0.0) { continue; }
        let way = other.position - position;
        light += other.color * exp(-smoke_between(position, other.position, 4)) / (4.0 * PI * (dot(way, way) + other.size));
    }
    textureStore(new_lit, id, vec4f(light, 1.0));
}

// The light on the way up to a distance, and in alpha how much of what is behind it gets through.
fn fire_before(ray: PicoVDBRay, distance: f32) -> vec4f {
    var fire = fire_start(PicoVDBRay(ray.origin, ray.tmin, ray.direction, distance, ray.width, ray.spread));
    var light = vec3f(0.0);
    var through = 1.0;
    while (through > 0.01 && fire_next(&fire)) {
        for (var i = 0u; i < fire.count; i++) {
            let t = fire.start + (f32(i) + 0.5) * fire.step;
            let voxel = fire_at(&fire, t);
            if (voxel.a == 0.0 && voxel.r == 0.0) { continue; }
            let place = ray.origin + ray.direction * t - look.origin;
            let added = voxel.rgb + voxel.a * SMOKE * textureSampleLevel(lit, picovdb_sampler, place / look.size, 0.0).rgb;
            let after = exp(-voxel.a * fire.step);
            // The exact light of a step that is the same all along.
            light += through * added * select((1.0 - after) / voxel.a, fire.step, voxel.a * fire.step < 1e-3);
            through *= after;
        }
    }
    steps += fire.smoke.steps + fire.flame.steps;
    return vec4f(light, through);
}

// The floor in the light of the fire. The position is from the corner of the box.
fn floor_light(position: vec3f) -> vec3f {
    var light = vec3f(0.0);
    for (var i = LIGHTS; i < LIGHTS + FEW_LIGHTS; i++) {
        let way = lights[i].position - position;
        let square = dot(way, way) + lights[i].size;
        light += lights[i].color * max(way.y, 0.0) / (square * sqrt(square));
    }
    return NIGHT + BACKGROUND / PI * light;
}

@compute @workgroup_size(8, 8)
fn burn(@builtin(global_invocation_id) id: vec3u) {
    pixel = id.xy + vec2u(0u, view.row);
    if (any(pixel >= view.size)) { return; }
    let ray = next_ray();
    let to_floor = floor_distance(ray);
    let fire = fire_before(ray, to_floor);
    var light = fire.rgb;
    if (view.section == SECTION_FOG) {
        light += fire.a;
    } else if (view.show == SHOW_STEPS) {
        light = color_of_steps();
    } else {
        light += fire.a * select(NIGHT, floor_light(ray.origin + ray.direction * to_floor - look.origin), to_floor < FAR);
        // As on film, what is bright turns yellow and then white.
        light = 1.0 - exp(-light);
    }
    add_sample(light);
}
