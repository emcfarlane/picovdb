// Draws a figure that moves, as an example of a cage. This file goes after picovdb.wgsl,
// cage.wgsl and scene.wgsl, and uses the bindings, constants and functions of the last one.
//
// Its rays can't step from leaf to leaf as those of scene.wgsl do, since the leaves are not where
// the tree says. So the rasterizer finds the leaf for each pixel. It also draws the figure as seen
// from the light, once for each direction that light comes from. These pictures are shadow maps,
// called maps here. They say which parts are in the shadow.
//
// - leaf_corner and find_surface draw the leaves, and write the piece and the distance of each pixel.
// - leaf_corner and find_shadow draw a map.
// - draw_figure works out the exact hit of each pixel, and its light.

@group(2) @binding(0) var<uniform> picovdb_cage: PicoVDBCage;
@group(2) @binding(1) var picovdb_cage_points: texture_3d<f32>;

// What the leaves are drawn from: the camera, or a light.
struct Lens {
    matrix: mat4x4f, // from voxels to clip space
    eye: vec4f, // where the rays start, for picovdbCageVertex
}

@group(2) @binding(6) var<uniform> lens: Lens;

struct Corner {
    @builtin(position) position: vec4f,
    @location(0) start: vec3f,
    @location(1) end: vec3f,
    @location(2) way: vec3f, // from the eye
    @location(3) @interpolate(flat, either) piece: u32,
}

@vertex
fn leaf_corner(@location(0) first: vec4i, @location(1) leaf: u32, @builtin(vertex_index) index: u32) -> Corner {
    let vertex = picovdbCageVertex(first, leaf, index, lens.eye);
    return Corner(lens.matrix * vec4f(vertex.position, 1.0), vertex.start, vertex.end, vertex.position - lens.eye.xyz, vertex.piece);
}

struct Found {
    @location(0) found: vec2u, // the piece, and the distance as the bits of an f32
    @builtin(frag_depth) depth: f32,
}

const NOTHING = 0xFFFFFFFFu; // the piece of a pixel without a surface

@fragment
fn find_surface(in: Corner) -> Found {
    let share = picovdbCageFind(in.piece, in.start, in.end);
    if (share < 0.0) { discard; }
    // Depth is NEAR in figure.ts divided by how far ahead a point is. Any closer than NEAR gets 1.
    return Found(vec2u(in.piece, bitcast<u32>(share * length(in.way))), min(in.position.z / share, 1.0));
}

// The same for a map. The depth at the start of a ray, nearest to the light, is 1 more than at its end.
@fragment
fn find_shadow(in: Corner) -> @builtin(frag_depth) f32 {
    let share = picovdbCageFind(in.piece, in.start, in.end);
    if (share < 0.0) { discard; }
    return in.position.z + 1.0 - share;
}

struct Map {
    matrix: mat4x4f, // of its lens, from voxels to clip space
    to_light: vec3f,
    texel: f32, // its size, in voxels
}

const SKY_MAPS = 4u;

struct Maps {
    maps: array<Map, 1 + SKY_MAPS>, // the one of the key light, then those of the sky
    shift: vec2f, // where the rays go through their pixels, from 0 to 1
}

@group(2) @binding(2) var<uniform> light_from: Maps;
@group(2) @binding(3) var all_maps: texture_depth_2d_array;
@group(2) @binding(4) var nearer: sampler_comparison;
@group(2) @binding(5) var picture: texture_2d<u32>;

// How much of the light of a map gets to a point, from 0 to 1.
fn lit_from(map: u32, position: vec3f, normal: vec3f) -> f32 {
    let light = light_from.maps[map];
    // The 4 texels that are read are up to 1.5 away. Without this distance a surface shades itself.
    let at = light.matrix * vec4f(position + normal * 1.5 * light.texel, 1.0);
    // The depth is 0 where the map is empty, as at its edges, which stand for all that is further
    // out. It is less than that behind the ball.
    return textureSampleCompareLevel(all_maps, nearer, at.xy * vec2f(0.5, -0.5) + 0.5, map, max(at.z, 0.0));
}

fn figure_light(ray: PicoVDBRay, surface: Surface) -> vec3f {
    let to_floor = floor_distance(ray);
    let is_floor = to_floor < surface.distance;
    let distance = min(surface.distance, to_floor);
    if (distance >= FAR) { return BACKGROUND; }

    let normal = select(surface.normal, vec3f(0.0, 1.0, 0.0), is_floor);
    let position = ray.origin + ray.direction * distance;
    let to_key = light_from.maps[0].to_light;
    let facing = max(dot(normal, to_key), 0.0);
    var lit = 0.0;
    if (facing > 0.0) { lit = lit_from(0u, position, normal); }

    // The directions to the sky are spread evenly all around, so each counts by its angle.
    var sky = vec3f(0.0); // the light from all around
    var dark = 0.0; // how much of it the figure hides
    for (var i = 1u; i <= SKY_MAPS && !IS_MOVING; i++) {
        let way = light_from.maps[i].to_light;
        let share = 4.0 / f32(SKY_MAPS) * max(dot(normal, way), 0.0);
        if (share == 0.0) { continue; }
        let hidden = 1.0 - lit_from(i, position, normal);
        dark += share * hidden;
        // Other parts of the figure send back some light too.
        sky += share * mix(light_around(position, way), surface.color * 0.15, hidden);
    }
    if (is_floor) {
        // It only shows how much of its light is missing, so it has no end that shows.
        return BACKGROUND * (1.0 - (KEY / PI * facing * (1.0 - lit) + SKY * dark) / (KEY / PI * facing + SKY));
    }
    let half_way = normalize(to_key - ray.direction);
    let key = KEY / PI * facing * lit * (surface.color + 0.5 * pow(max(dot(normal, half_way), 0.0), 90.0));
    if (IS_MOVING) { return key + surface.color * mix(BACKGROUND * 0.4, SKY * 0.8, 0.5 + 0.5 * normal.y); }
    let shine = 0.04 + 0.6 * pow(1.0 - max(dot(normal, -ray.direction), 0.0), 5.0);
    // Reflections have no maps. They are as dark as the light from all around is here.
    let reflection = light_around(position, reflect(ray.direction, normal)) * max(1.0 - dark, 0.0);
    return key + surface.color * (1.0 - shine) * sky + shine * reflection;
}

@compute @workgroup_size(8, 8)
fn draw_figure(@builtin(global_invocation_id) id: vec3u) {
    pixel = id.xy;
    if (any(pixel >= view.size)) { return; }
    let at = (vec2f(pixel) + light_from.shift) / vec2f(view.size) * 2.0 - 1.0;
    let ray = PicoVDBRay(view.eye, 0.0, normalize(view.forward + at.x * view.right - at.y * view.up), FAR, 0.0, view.spread);
    var surface = Surface(FAR, vec3f(0.0), vec3f(0.0));
    let found = textureLoad(picture, pixel, 0).xy;
    if (found.x != NOTHING) {
        let solved = picovdbCageSolve(found.x, ray, bitcast<f32>(found.y));
        let normal = normalize(solved.normal);
        surface.distance = solved.hit.distance;
        // Next to an outline, the mean bend of a cell can turn the normal a little away from the camera.
        // Mirror it back. If it were turned around, it would point into the figure and get no light.
        surface.normal = select(normal, reflect(normal, ray.direction), dot(normal, ray.direction) > 0.0);
        let paint = picovdbHitColor(solved.ray, solved.hit);
        surface.color = mix(BASE, paint.rgb, paint.a);
        if (view.show == SHOW_LEVELS) { surface.color = color_of_scale(f32(1u << (found.x >> PICOVDB_CAGE_LEVEL_SHIFT))); }
    }
    if (view.section == SECTION_SURFACE) {
        add_sample(surface.color + surface.normal * surface.distance);
        return;
    }
    add_sample(figure_light(ray, surface));
}
