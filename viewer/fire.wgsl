// Draws a frame of a sequence as fire and smoke at night. It goes after scene.wgsl, whose view,
// random numbers and tones it shares. First three kernels work out the light in the smoke. The
// rays of the camera then only look it up.

struct Look {
    origin: vec3f, // the voxel of the first texel
    glow: f32, // of the hottest flame, per voxel
    flame: f32, // what makes the largest value of a flame 1
}

// A part of the fire as one light.
struct Light {
    color: vec3f, // all light that it gives off
    size: f32, // the square of how far its flames are from the middle
    position: vec3f,
}

@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(1) var frame: texture_3d<f32>; // density is red, and flame is green
@group(1) @binding(2) var frame_sampler: sampler;
// A texel for each 4³ voxels: the light that they give off, and how much of what passes gets lost.
@group(1) @binding(3) var cells: texture_3d<f32>;
@group(1) @binding(4) var<storage> lights: array<Light, LIGHTS + FEW_LIGHTS>;
@group(1) @binding(5) var lit: texture_3d<f32>; // the light that comes to the same voxels
@group(1) @binding(6) var new_cells: texture_storage_3d<rgba16float, write>;
@group(1) @binding(7) var<storage, read_write> new_lights: array<Light, LIGHTS + FEW_LIGHTS>;
@group(1) @binding(8) var new_lit: texture_storage_3d<rgba16float, write>;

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
fn burning(value: vec2f) -> vec4f {
    let heat = saturate((value.g * look.flame - 0.03) / 0.97);
    return vec4f(look.glow * pow(heat, 1.5) * black_body(mix(1300.0, 2100.0, heat)), value.r * view.extinction);
}

@compute @workgroup_size(4, 4, 4)
fn make_cells(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= textureDimensions(new_cells))) { return; }
    let size = vec3f(textureDimensions(frame));
    var sum = vec4f(0.0);
    // Each sample is the mean of 8 voxels.
    for (var i = 0u; i < 8u; i++) {
        let corner = vec3f(vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u));
        sum += burning(textureSampleLevel(frame, frame_sampler, (vec3f(id) * CELL + 1.0 + 2.0 * corner) / size, 0.0).rg);
    }
    textureStore(new_cells, id, sum / 8.0);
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
        sum += textureSampleLevel(cells, frame_sampler, mix(start, end, (f32(i) + 0.5) / f32(count)) / (vec3f(textureDimensions(cells)) * CELL), 0.0).a;
    }
    return sum * distance(start, end) / f32(count);
}

@compute @workgroup_size(4, 4, 4)
fn make_lit(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= textureDimensions(new_lit))) { return; }
    let position = (vec3f(id) + 0.5) * CELL;
    let to_end = box_of(position, view.to_key).y;
    var light = MOON * (0.25 + exp(-smoke_between(position, position + view.to_key * to_end, i32(ceil(to_end / CELL)))));
    for (var i = 0u; i < LIGHTS; i++) {
        let other = lights[i];
        if (other.color.r == 0.0) { continue; }
        let way = other.position - position;
        light += other.color * exp(-smoke_between(position, other.position, 4)) / (4.0 * PI * (dot(way, way) + other.size));
    }
    textureStore(new_lit, id, vec4f(light, 1.0));
}

// Where a ray enters and leaves the box. The origin is in voxels from the corner of the box.
fn box_of(origin: vec3f, direction: vec3f) -> vec2f {
    let a = -origin / direction;
    let b = (vec3f(textureDimensions(frame)) - origin) / direction;
    let near = min(a, b);
    let far = max(a, b);
    return vec2f(max(max(near.x, near.y), max(near.z, 0.0)), min(far.x, min(far.y, far.z)));
}

// The light on the way up to a distance, and in alpha how much of what is behind it gets through.
fn fire_before(ray: PicoVDBRay, distance: f32) -> vec4f {
    let origin = ray.origin - look.origin + 0.5;
    let size = vec3f(textureDimensions(frame));
    let range = box_of(origin, ray.direction);
    let end = min(range.y, distance);
    // From far away a pixel is wider than a voxel.
    let step = max(1.0, range.x * ray.spread);
    var light = vec3f(0.0);
    var through = 1.0;
    // A still picture starts each ray at another place, so its steps don't show.
    for (var t = range.x + step * select(random(4u).x, 0.5, IS_MOVING); t < end && through > 0.01; t += step) {
        steps++;
        let place = (origin + ray.direction * t) / size;
        let voxel = burning(textureSampleLevel(frame, frame_sampler, place, 0.0).rg);
        if (voxel.a == 0.0 && voxel.r == 0.0) { continue; }
        let added = voxel.rgb + voxel.a * SMOKE * textureSampleLevel(lit, frame_sampler, place, 0.0).rgb;
        let after = exp(-voxel.a * step);
        // The exact light of a step that is the same all along.
        light += through * added * select((1.0 - after) / voxel.a, step, voxel.a * step < 1e-3);
        through *= after;
    }
    return vec4f(light, through);
}

// The floor in the light of the fire.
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
        light += fire.a * select(NIGHT, floor_light(ray.origin + ray.direction * to_floor - look.origin + 0.5), to_floor < FAR);
        // As on film, what is bright turns yellow and then white.
        light = 1.0 - exp(-light);
    }
    add_sample(light);
}
