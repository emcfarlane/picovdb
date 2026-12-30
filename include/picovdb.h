/* C ABI for the PicoVDB library (src/c_api.zig).
 * Struct layouts must stay in sync with src/c_api.zig, stl.ts and edit.ts. */
#ifndef PICOVDB_H
#define PICOVDB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PICOVDB_ABI_VERSION 6

/* Error codes: 0 is success; map to strings with picovdb_error_string(). */
#define PICOVDB_ERROR_PARSE (-1)
#define PICOVDB_ERROR_OOM (-2)
#define PICOVDB_ERROR_EMPTY_MESH (-3)
#define PICOVDB_ERROR_NON_FINITE (-4)
#define PICOVDB_ERROR_BAD_OPTIONS (-5)
#define PICOVDB_ERROR_TOO_MANY_VOXELS (-6)
#define PICOVDB_ERROR_BAD_GEOMETRY (-7)
#define PICOVDB_ERROR_BAD_FILE (-8)
#define PICOVDB_ERROR_NO_GRID (-9)
#define PICOVDB_ERROR_UNSUPPORTED (-10)
#define PICOVDB_ERROR_STOPPED (-11)
#define PICOVDB_ERROR_IN_USE (-12)

/* How distances are stored. */
typedef enum {
    PICOVDB_VALUE_F32 = 0,
    PICOVDB_VALUE_U8 = 1,
    PICOVDB_VALUE_U16 = 2,
    PICOVDB_VALUE_F16 = 3
} picovdb_value_type;

/* The value_type for picovdb_model_open that keeps the one of the file. */
#define PICOVDB_VALUE_KEEP 0xffffffffu

/* Cheap pre-voxelization pass: triangle count + world bounds. */
typedef struct {
    uint32_t triangle_count;
    float bbox_min[3];
    float bbox_max[3];
} picovdb_mesh_info;

/* Calls job(work, i) for each i below count, side by side if it can, and returns
 * once all calls have. dispatch_apply does that. */
typedef void (*picovdb_run)(void *context, void (*job)(void *work, uint32_t i), void *work, uint32_t count);

typedef struct {
    /* Fail with PICOVDB_ERROR_TOO_MANY_VOXELS if the voxel estimate (mesh bbox
     * dilated by the narrow band) exceeds this; 0 = unlimited. Peak memory is at
     * most about 16 bytes per estimated voxel, next to that of the mesh. */
    uint64_t max_voxels;
    float voxels_per_unit; /* grid resolution, voxels per world unit; > 0 */
    float half_width;      /* narrow band half-width in voxels; 0 => 3.0 */
    uint32_t value_type;   /* picovdb_value_type */
    float rotate_deg[3];   /* applied about x, then y, then z; zeros = none */
    /* How many coarser levels to add at most, each at half the resolution of
     * the one before. They stop when one is at most 128 voxels across. */
    uint32_t max_levels;
    /* Shares the work between threads, as picovdb_set_jobs does. NULL => all of it
     * is done in the calling thread. The file is the same to the byte. */
    uint32_t job_count;
    picovdb_run run;
    void *context;
} picovdb_mesh_to_grid_options;

/* Counts of the full resolution. */
typedef struct {
    uint64_t active_voxels;
    uint64_t surface_voxels;
    uint32_t leaf_count;
    uint32_t lower_count;
    uint32_t upper_count;
    int32_t bbox_min[3]; /* index-space bounds of active voxels */
    int32_t bbox_max[3];
    float world_min[3]; /* post-rotation mesh bounds, world units */
    float world_max[3];
} picovdb_grid_stats;

typedef struct {
    const uint8_t *data; /* encoded .pvdb; release with picovdb_buffer_free */
    size_t len;
    picovdb_grid_stats stats;
} picovdb_buffer;

uint32_t picovdb_abi_version(void);

/* Allocation helpers for the wasm caller to stage input bytes inside linear
 * memory; native callers can pass their own pointers and ignore these. */
void *picovdb_alloc(size_t len);
void picovdb_free(void *ptr, size_t len);

int32_t picovdb_stl_info(const uint8_t *stl, size_t len, picovdb_mesh_info *out);

/* Turns a triangle mesh into an encoded .pvdb narrow-band SDF grid.
 * points are xyz triples (world units), triangles are vertex index triples.
 * All triangles have to face the same way, out or in. Parts can overlap, and
 * small holes do no harm.
 * Distances of up to a voxel are exact. Some further out are off a little. */
int32_t picovdb_mesh_to_grid(const float *points, uint32_t point_count,
                             const uint32_t *triangles, uint32_t triangle_count,
                             const picovdb_mesh_to_grid_options *opts,
                             picovdb_buffer *out);

/* One-shot STL (binary or ASCII) -> encoded .pvdb; see picovdb_mesh_to_grid. */
int32_t picovdb_stl_to_grid(const uint8_t *stl, size_t len,
                            const picovdb_mesh_to_grid_options *opts,
                            picovdb_buffer *out);

void picovdb_buffer_free(picovdb_buffer *buf);

/* A model is one grid of distances that can be edited. Use it from one
 * thread at a time, except for picovdb_closest. Positions and sizes are in
 * voxels. A call that fails leaves the model as it was, except for a clay,
 * flatten, or custom stroke (see picovdb_stroke and picovdb_stroke_custom). */
typedef struct picovdb_model picovdb_model;

/* Opens a grid of a file by its name, or the first one for NULL. Coarser levels
 * are left out, and all channels are kept. value_type is how the model stores
 * its distances from then on, also when it is saved: PICOVDB_VALUE_KEEP, or
 * another one. Open PICOVDB_VALUE_U8 as PICOVDB_VALUE_U16 to sculpt, as a gentle
 * smooth brush does less than a step of 8 bits. The file's bytes can go once
 * this returns. */
int32_t picovdb_model_open(const uint8_t *file, size_t len, const char *name,
                           uint32_t value_type, picovdb_model **out);

/* A model with nothing in it. half_width is that of the narrow band in voxels;
 * 0 => 3.0. PICOVDB_VALUE_U16 is the best value_type for most models. */
int32_t picovdb_model_create(float half_width, uint32_t value_type,
                             picovdb_model **out);

/* Another model like this one, with nothing to undo. */
int32_t picovdb_model_copy(const picovdb_model *model, picovdb_model **out);

/* A copy of the model from before its last step, with nothing to undo. That
 * step must be a picovdb_combine, and undo must still have it. Otherwise
 * this returns PICOVDB_ERROR_BAD_OPTIONS. While a picovdb_fill uses the
 * model, it returns PICOVDB_ERROR_IN_USE. The call ends the stroke. */
int32_t picovdb_model_copy_before_combine(picovdb_model *model, picovdb_model **out);

void picovdb_model_free(picovdb_model *model);

/* Writes models as the grids of one file, in this order, and makes at most
 * max_levels coarser levels of each. Release *out with picovdb_free. */
int32_t picovdb_save(const picovdb_model *const *models,
                     const char *const *names, uint32_t count,
                     uint32_t max_levels, uint8_t **out, size_t *out_len);

/* Saves models again and again, while they are edited: picovdb_saver_copy takes
 * a copy, which takes about 10 ms, and picovdb_saver_write makes the file from
 * it, on any thread. A saver keeps its last file and takes the parts that are
 * the same from there, so a save after a small edit is quick. It does one call
 * at a time. */
typedef struct picovdb_saver picovdb_saver;

int32_t picovdb_saver_create(picovdb_saver **out);
void picovdb_saver_free(picovdb_saver *saver);

/* Lets picovdb_saver_write share its work, as picovdb_set_jobs does for brushes. */
void picovdb_saver_set_jobs(picovdb_saver *saver, picovdb_run run, void *context, uint32_t count);

/* Copies models for the next file, with the options of picovdb_save. Call it where
 * they are edited. They can change or go once this returns. */
int32_t picovdb_saver_copy(picovdb_saver *saver, const picovdb_model *const *models,
                           const char *const *names, uint32_t count, uint32_t max_levels);

/* Writes the file of the last copy. *out stays with the saver, until it writes the
 * next one or is freed. After an error the call can be tried again. Run it and its
 * jobs at a lower priority than the brushes, or strokes stall while it runs. */
int32_t picovdb_saver_write(picovdb_saver *saver, const uint8_t **out, size_t *out_len);

/* What a brush does. The brushes keep the paint that is there, and move takes it
 * along. For exact shapes and for paint, see picovdb_stamp and picovdb_paint_dabs. */
typedef enum {
    /* Removes ridges and fills dents that are narrower than about half its
     * radius, a little more with each call. With a radius of 12 voxels or
     * less, it only evens out detail that is a few voxels wide. */
    PICOVDB_SMOOTH = 0,
    /* Drags the surface from one end of a dab to the other. */
    PICOVDB_MOVE = 1,
    /* Adds a layer to the surface, or digs one off if the strength is
     * negative. It fills hollows before it raises what is already high, and
     * adds another layer each time it passes. Use it to sculpt. */
    PICOVDB_CLAY = 2,
    /* Lowers what stands out from the surface under the brush, and never
     * fills a hollow. A stroke leaves a strip that is flat across its width
     * and follows the surface along its length. On a ball, the strip is still
     * round from end to end. Clear edges stay sharp. Next to a step or a high
     * ridge, the brush flattens only one of the two levels, so a stroke along
     * the top of the ridge leaves it as it is. To take it down, stroke across
     * it with a radius of at least twice its width and twice its height. */
    PICOVDB_FLATTEN = 3
} picovdb_brush_kind;

typedef struct {
    uint32_t kind; /* picovdb_brush_kind */
    /* How strong the brush is. What it means depends on the kind:
     * - Smooth: how much one call smooths, from 0 to 1.
     * - Move: how far the surface follows the brush, from 0 to 1.
     * - Clay: how thick the layer is, from -1 to 1. At 1, each pass over a
     *   flat surface adds about 0.3 of the radius along its middle. Below 0,
     *   the brush digs.
     * - Flatten: how fast the surface gets flat, from 0 to 1.
     *
     * The strength and the radius can change from call to call, for example
     * with the pressure of a pen. The clay and flatten brushes work as they
     * move. If you hold one still, it soon stops changing the surface. */
    float strength;
    /* 1 if the dabs come in pairs, as for a mirrored stroke, or 0. The first
     * dab of each pair is for one side, and the second is for the other.
     * Work out the mirrored dabs yourself. The plane between the sides can
     * be anywhere. If one side has nothing to do, give its dab a radius of
     * 0.
     *
     * Where both sides overlap and go the same way, they do about as much as
     * one side alone, and leave no crease. Where the sides of a clay or
     * flatten brush cross, each does its own part, so a clay stroke straight
     * across the middle lays about twice as much. For a smooth brush, the
     * result is the same as without pairs.
     *
     * If the solid and the dabs are mirror images across the plane x = 0, so
     * is the result. Across another plane, the sides can differ by a small
     * part of a voxel. A smooth brush with a radius over 12 voxels is an
     * exception: next to small detail, its sides can differ by about a voxel
     * after one call, and by more after many. */
    uint32_t pairs;
    /* 1 to use `curve`, or 0 for the default: 1 and 2/3 for clay and
     * flatten, and 1/2 and 1/6 for move. */
    uint32_t has_curve;
    /* How the strength of a move, clay, or flatten brush falls from its
     * middle to its edge. The two numbers, each from 0 to 1, raise it in
     * between: the first mostly at about half the radius, and the second
     * mostly at about 0.7 of it. Zeros give a narrow brush that acts mostly
     * in its middle. Ones give a wide brush that stays strong until close to
     * its edge. A smooth brush ignores it.
     *
     * To draw the curve, let s be the square of the distance from the
     * middle, in radii, and a and b the two numbers. The part of the
     * strength that is left there is
     * (1 - s)^4 + 4 a s (1 - s)^3 + 6 b s^2 (1 - s)^2. */
    float curve[2];
} picovdb_brush;

/* A ball moved from one point to another, which can be the same. */
typedef struct {
    float from[3];
    float to[3];
    float radius;
} picovdb_dab;

/* Fills the dabs with solid, also in empty space (PICOVDB_UNION), or empties them
 * (PICOVDB_SUBTRACT). Use it to start a solid, to draw a tube, or to cut a hole.
 * The dabs give the exact shape. The new surface has the color, and is bare if
 * that covers nothing. PICOVDB_INTERSECT is PICOVDB_ERROR_BAD_OPTIONS.
 *
 * This is part of a stroke, as picovdb_stroke is: all calls until
 * picovdb_stroke_end are one step to undo. While the pointer moves, place the
 * dabs on the surface from before the stroke (PICOVDB_BEFORE_STROKE). Otherwise
 * the solid climbs up what it adds, or gets deeper with each call. If a call
 * fails, the model stays as it was.
 *
 * To mirror it, pass the dabs of both sides in one call, and leave out a side
 * that has nothing to do. Each dab needs a radius above 0, or this is
 * PICOVDB_ERROR_BAD_OPTIONS. */
int32_t picovdb_stamp(picovdb_model *model, uint32_t op, const picovdb_dab *dabs,
                      uint32_t count, const uint8_t color[4]);

/* Paints the surface inside the dabs, as a part of a stroke. The color is sRGB,
 * and how much it covers. Place the dabs on the surface as it is now. Mirror it
 * as picovdb_stamp. */
int32_t picovdb_paint_dabs(picovdb_model *model, const picovdb_dab *dabs,
                           uint32_t count, const uint8_t color[4]);

/* Applies a brush along some dabs. Call it each time the pointer moves, and
 * call picovdb_stroke_end when it lifts. All calls until then are one step
 * to undo.
 *
 * A smooth brush treats the dabs of a call as one shape. The other brushes
 * take them in order and go on from the last call. So pass the path since
 * then, and start it exactly where the last dab ended. If you trace that
 * point again, a clay brush that is held still adds another layer with each
 * call.
 *
 * The number of dabs that a path is cut into makes little difference. A dab
 * of a clay or flatten brush can be at most 256 times as long as its radius,
 * and so can the whole path of a call with a move brush.
 *
 * Where to place the dabs depends on the brush:
 * - Clay, flatten, and smooth: on the surface as it is now.
 * - Move: on the surface when the stroke starts. After that, keep the same
 *   distance from the camera, and the surface follows the pointer. If you
 *   trace again for each call, the brush slides along the surface instead.
 *
 * The call returns PICOVDB_ERROR_BAD_OPTIONS if the strength or the curve is
 * out of its range, or if a dab is too long or has no radius. With pairs,
 * the number of dabs must be even, and only one dab of each pair needs a
 * radius.
 *
 * If a call fails, the model stays as it was, with one exception. A clay or
 * flatten call that fails partway, such as when memory runs out, can leave a
 * part of its changes. They belong to the stroke, so picovdb_undo takes back
 * the whole stroke. If the stroke has changed nothing yet, picovdb_undo
 * takes back the step before it. */
int32_t picovdb_stroke(picovdb_model *model, const picovdb_brush *brush,
                       const picovdb_dab *dabs, uint32_t count);
void picovdb_stroke_end(picovdb_model *model);

/* A custom brush at one place of its stroke. Lengths are in voxels. */
typedef struct {
    float center[3];
    float radius;
    /* How far this tip moves the surface in its middle where the function
     * gives 1. It is only a part of what the stroke does there. It has the sign
     * of the brush's amount. */
    float amount;
    /* The mean direction that the surface around the tip faces, with a length
     * of 1, and its mean height along that direction, from the center. */
    float up[3];
    float height;
    /* The direction in which the brush moves, with a length of 1, or zeros for
     * a tap. */
    float direction[3];
    /* How far the brush has come on this side without a break. It goes on from
     * call to call. It starts at 0 where a dab doesn't start exactly where the
     * last one ended, and after a dab with a radius of 0. */
    float along;
    uint32_t side; /* 0, or 1 for the second dab of each pair */
} picovdb_tip;

/* Fills `out` with how much of its amount a tip does, for 512 voxels: those at
 * origin + (x, y, z) for x, y and z from 0 to 7. z counts fastest. With 1 the
 * surface moves as a plain brush would move it: by the amount of the tip, times
 * the curve of the brush. The library multiplies by both. With 0 it stays, and
 * below zero it goes the other way.
 *
 * `values` has the distances from the surface, negative inside. `normals` has
 * x, y and z of the direction away from it, with a length of 1, or less where
 * that isn't clear. So the place on the surface that belongs to a voxel is
 *     voxel - value * normal
 * Work out from there how far the brush is away.
 *
 * You get the far side of a thin wall too. Multiply by max(dot(normal, up), 0)
 * to leave that side alone, as clay does.
 *
 * What you give counts only where that place is less than a radius from the
 * center, and only next to the surface. `out` comes with 1 there and 0
 * elsewhere, so you can skip the others. Where it counts, it has to be a number.
 *
 * Tips act in small steps, and each voxel can be asked for many times. The
 * function gets one tip at a time. The library adds them up, and weighs the two
 * sides of a pair against each other as for a clay brush.
 *
 * The jobs of picovdb_set_jobs call this side by side. It must not use the
 * model. Return 0, or something else to stop: picovdb_stroke_custom then returns
 * PICOVDB_ERROR_STOPPED. */
typedef int32_t (*picovdb_factors)(void *context, const picovdb_tip *tip, const float origin[3],
                                   const float values[512], const float normals[3][512],
                                   float out[512]);

/* A brush whose effect comes from a function. */
typedef struct {
    picovdb_factors factors;
    void *context; /* for your function */
    /* How far a stroke moves the surface along its middle where the function
     * gives 1, in radii, from -1 to 1. Clay of full strength has 0.3. A tap
     * does about 0.7 of that, and at most 64 voxels. */
    float amount;
    /* The most that the function gives, above or below zero, from 1 to 8. More
     * than that counts as this much. The surface moves at most a voxel in one step,
     * so with a larger factor there are more steps, and each does less. */
    float largest_factor;
    uint32_t pairs; /* as in picovdb_brush */
    /* How the brush falls from its middle to its edge, as in picovdb_brush. Set
     * has_curve to 0 for the default of clay. */
    uint32_t has_curve;
    float curve[2];
} picovdb_custom_brush;

/* Does the same as picovdb_stroke with a brush of your own. It goes over the
 * surface as a clay brush does, and keeps the paint. So place the dabs on the
 * surface as it is now, pass the path since the last call, and start it exactly
 * where the last dab ended. A dab that starts elsewhere starts a new way.
 *
 * It returns PICOVDB_ERROR_BAD_OPTIONS if a number of the brush is out of its
 * range, if a dab isn't right (see picovdb_stroke), or if the function gives
 * something that isn't a number.
 *
 * If the function stops the call, or it fails partway in another way, the model
 * can have a part of its changes, as after a clay call that fails. It can still
 * be used. The changes belong to the stroke, so picovdb_undo takes back the whole
 * stroke. If the stroke has changed nothing yet, picovdb_undo takes back the step
 * before it. To find out, compare `current` of picovdb_get_history with the one
 * from before the stroke. */
int32_t picovdb_stroke_custom(picovdb_model *model, const picovdb_custom_brush *brush,
                              const picovdb_dab *dabs, uint32_t count);

/* Edits of a whole model. Each call ends the stroke, and is one step to undo if it
 * changes anything. */

typedef enum {
    PICOVDB_UNION = 0,     /* what is in either of them */
    PICOVDB_SUBTRACT = 1,  /* what is in the model and not in the other one */
    PICOVDB_INTERSECT = 2  /* what is in both */
} picovdb_combine_op;

/* Where the other model goes: it is scaled, then turned, then moved. Its values
 * stay as they are if it is only moved by whole voxels and turned by quarters.
 * Otherwise they are taken from between its voxels. */
typedef struct {
    float scale;       /* the same along all axes; > 0 */
    float rotation[4]; /* a quaternion with a length of 1: x, y, z, w */
    float move[3];     /* voxels */
} picovdb_placement;

/* Joins a model with another one, which can be the same. NULL leaves the other
 * one where it is. To turn a model, join it to one with nothing in it. A voxel
 * has the paint and the channels of the model that gave it its surface, so a cut
 * shows the paint of the one that cuts. A channel that only the other model has is
 * left out: add it with picovdb_channel first.
 *
 * `blend` is the radius of the round seam between the two solids, in voxels.
 * It can be up to 64, and 0 leaves a sharp edge. A union fills the corner
 * where the surfaces meet. A cut or an intersection rounds off the edge
 * there. The seam has exactly this radius where the surfaces meet at a right
 * angle, and it reaches at most this far from each of them. A voxel on the
 * seam takes the paint and the channels of the nearer surface, or those of
 * the model if both are equally near.
 *
 * In a union, the solids don't have to touch. Where the gap between them is
 * smaller than the blend, their surfaces bulge toward each other. Where it
 * is less than about 0.6 of the blend, they join.
 *
 * Thin walls change too. A cut or an intersection thins a wall that it would
 * leave thinner than the blend, and removes one that it would leave thinner
 * than about 0.6 of the blend. A wall that the other solid only comes near
 * can also get thinner or go away. A union thickens the back of a wall that
 * is thinner than the blend. */
int32_t picovdb_combine(picovdb_model *model, const picovdb_model *other,
                        const picovdb_placement *placement, uint32_t op, float blend);

/* Changes the blend of the last step, for example while the user drags a
 * slider. The result is the same as if that picovdb_combine had used this
 * blend, and it stays one step to undo. Only the seam is computed again, so
 * this is faster than an undo and a new join if the solids are large.
 *
 * The last step must be a picovdb_combine, and undo must still have it. Pass
 * the same model as `other`, unchanged since then. This returns
 * PICOVDB_ERROR_BAD_OPTIONS if there is no such step, or if the bounds or
 * the number of surface voxels of `other` changed. It doesn't notice other
 * changes, and the result can then be wrong.
 *
 * A picovdb_combine that changes nothing makes no step, so the last step is
 * then an earlier one. To find out, compare `current` of picovdb_get_history
 * before and after the picovdb_combine. If it is the same, call
 * picovdb_combine again with the new blend instead of this.
 *
 * Returns 1 if the step now has this blend, 0 if the step would change
 * nothing with it, or an error. With 0 or an error, the step keeps the old
 * blend. After a change, steps that were undone can't be redone. */
int32_t picovdb_reblend(picovdb_model *model, const picovdb_model *other, float blend);

typedef struct picovdb_shape picovdb_shape;

/* Fills the distances from the surface in voxels, negative inside, at
 * origin + step * (x, y, z) for x, y and z from 0 to 7. z counts fastest. They can
 * be too near to zero but not too far from it, as the library leaves out what is
 * far from the surface. The jobs of picovdb_set_jobs call this side by side. It
 * must not use the model. Return 0, or something else to stop: the edit then does
 * nothing, and returns PICOVDB_ERROR_STOPPED. */
typedef int32_t (*picovdb_distances)(const picovdb_shape *shape, const float origin[3],
                                     float step, float out[512]);

struct picovdb_shape {
    picovdb_distances distances;
    void *context; /* for your function, as are the args */
    float args[8];
    /* A box that the surface is in. Further out the function isn't asked. It can be
     * infinite, but not for PICOVDB_UNION. */
    float min[3];
    float max[3];
};

picovdb_shape picovdb_sphere(const float center[3], float radius);
/* half is half the size along each axis. The radius makes the edges round, and
 * adds to that. */
picovdb_shape picovdb_box(const float center[3], const float half[3], float radius);
/* A ball moved from one point to another. */
picovdb_shape picovdb_capsule(const float from[3], const float to[3], float radius);
/* Its ends are flat. */
picovdb_shape picovdb_cylinder(const float from[3], const float to[3], float radius);

/* Joins a model with a shape. The surface that it makes gets this color. Its
 * last number is how much the paint covers. `blend` is as for
 * picovdb_combine, but picovdb_reblend can't change it. */
int32_t picovdb_combine_shape(picovdb_model *model, const picovdb_shape *shape,
                              const uint8_t color[4], uint32_t op, float blend);

/* Moves all of the surface out by so many voxels, or in if it is below zero. Edges
 * get round where they move away from. Each part of the surface takes the paint and
 * the channels that are nearest to where it came from. To hollow a model, take a
 * smaller copy off it. More than 8 voxels take several rounds. */
int32_t picovdb_offset(picovdb_model *model, float amount);

/* The same edits, and the import of a mesh, with distances that a kernel works out
 * on a GPU: those in wgsl/fill_*.wgsl, or their translation. The library finds the
 * leaves that need some and hands them out in batches, some regions at a time. It
 * takes the distances back, and does all the rest.
 *
 *     picovdb_fill *fill;
 *     picovdb_fill_batch batch;
 *     picovdb_fill_offset(model, 2, &fill);
 *     while (picovdb_fill_next(fill, 4096, &batch) == 1) {
 *         // run the kernel
 *         picovdb_fill_put(fill, distances);
 *     }
 *     picovdb_fill_finish(fill);
 *     picovdb_fill_free(fill);
 *
 * Two batches can be out at once, so that the GPU works on one while the library
 * takes the distances of the other. ts/gpu/fill.ts does that.
 *
 * Calls that change one of the models fail with PICOVDB_ERROR_IN_USE until the fill
 * is freed, and neither can be freed before it. */
typedef struct picovdb_fill picovdb_fill;

typedef enum {
    PICOVDB_FILL_OFFSET = 0, /* wgsl/fill_offset.wgsl */
    PICOVDB_FILL_PLACE = 1,  /* wgsl/fill_place.wgsl */
    PICOVDB_FILL_MESH = 2,   /* wgsl/fill_mesh.wgsl */
} picovdb_fill_kernel;

typedef struct {
    const void *data;
    size_t len;
} picovdb_bytes;

/* The bytes are good until the next call for the fill. */
typedef struct {
    uint32_t kernel; /* picovdb_fill_kernel */
    uint32_t leaf_count;
    uint32_t result_count; /* of these leaves, which come first, it wants distances */
    uint32_t pass_count;   /* how often to run the passes of the kernel */
    /* Another number than that of the batch before if the arrays changed. */
    uint32_t source;
    picovdb_bytes params; /* PicoVDBFillBatch in wgsl/gen/fill.wgsl */
    picovdb_bytes leaves; /* PicoVDBFillLeaf for each leaf */
    /* What the kernel reads: the arrays of a grid as in picovdb_array, or the
     * points, the triangles and the close triangles of a mesh. */
    picovdb_bytes arrays[6];
} picovdb_fill_batch;

int32_t picovdb_fill_offset(picovdb_model *model, float amount, picovdb_fill **out);
/* This has no blend, so it leaves sharp edges. picovdb_reblend and
 * picovdb_model_copy_before_combine don't work after it. */
int32_t picovdb_fill_combine(picovdb_model *model, picovdb_model *other,
                             const picovdb_placement *placement, uint32_t op,
                             picovdb_fill **out);

/* The half_width can be up to 16 here. The bytes can go once these return. */
int32_t picovdb_fill_mesh(const float *points, uint32_t point_count,
                          const uint32_t *triangles, uint32_t triangle_count,
                          const picovdb_mesh_to_grid_options *opts, picovdb_fill **out);
int32_t picovdb_fill_stl(const uint8_t *stl, size_t len,
                         const picovdb_mesh_to_grid_options *opts, picovdb_fill **out);

/* Returns 1 for a batch, 0 if there are no more, or an error. It has at most so
 * many leaves, unless a single region has more. It also returns 0 if there may be
 * more once the batches that are out have their distances: then put them, and call
 * it again. */
int32_t picovdb_fill_next(picovdb_fill *fill, uint32_t most_leaves, picovdb_fill_batch *out);

/* Takes the distances of the first batch that is out: 512 for each leaf, z counts
 * fastest. PICOVDB_FILL_MESH gives the squares of them, and the library finds the
 * sides. */
int32_t picovdb_fill_put(picovdb_fill *fill, const float *distances);

/* Changes the model, which is one step to undo. Without it nothing changes. */
int32_t picovdb_fill_finish(picovdb_fill *fill);

/* Takes its place for a mesh: gives the file, as picovdb_mesh_to_grid does. */
int32_t picovdb_fill_encode(picovdb_fill *fill, uint32_t max_levels, picovdb_buffer *out);

void picovdb_fill_free(picovdb_fill *fill);

/* Gives points of the surface a color, from where they are in voxels and which way
 * the surface faces there. A color is sRGB, and how much of what is below it
 * covers. Jobs call this side by side. Return 0, or something else to stop. */
typedef int32_t (*picovdb_colors)(void *context, uint32_t count, const float (*points)[3],
                                  const float (*normals)[3], uint8_t (*out)[4]);

typedef struct {
    picovdb_colors colors;
    void *context; /* for your function */
} picovdb_paint_source;

/* Paint all of the surface: as a function says, with one color, or with an image.
 * That is sRGB with alpha, row by row from the top. It is projected along each
 * axis, and repeats every `size` voxels from left to right. Its top is up (+y) on
 * the sides, and to the back (-z) on faces up and down. */
int32_t picovdb_paint(picovdb_model *model, const picovdb_paint_source *paint);
int32_t picovdb_paint_color(picovdb_model *model, const uint8_t color[4]);
int32_t picovdb_paint_image(picovdb_model *model, const uint8_t (*pixels)[4],
                            uint32_t width, uint32_t height, float size);

typedef enum {
    PICOVDB_NOW = 0,
    PICOVDB_BEFORE_STROKE = 1 /* the same as now if no stroke is open */
} picovdb_when;

typedef struct {
    float distance;    /* along the ray or to the point, in voxels */
    int32_t voxel[3];  /* whose cell the surface passes through there */
    uint32_t surface;  /* its index, for the colors and the channels */
    float normal[3];   /* out of the surface, with a length of 1 */
} picovdb_hit;

/* Finds the first surface along a ray, no further than so many voxels, such
 * as what is under the pointer. The direction can have any length but 0. To
 * place the dabs of picovdb_stamp, pass PICOVDB_BEFORE_STROKE. For the
 * brushes, pass PICOVDB_NOW (see picovdb_stroke). A ray that
 * starts behind the surface hits where it comes to it. Returns 1, or 0 if
 * there is nothing, or an error. */
int32_t picovdb_trace(const picovdb_model *model, const float origin[3],
                      const float direction[3], float max_distance,
                      uint32_t when, picovdb_hit *out);

/* Finds the place on the surface that is closest to a point. The distance is
 * negative inside. The place is at point - normal * distance. Coordinates can be
 * up to 2^30.
 * Returns 1, or 0 if nothing is within max_distance, or an error. On 0, the
 * distance is max_distance, or -max_distance inside. The normal is 0, `surface`
 * is 0xffffffff, and `voxel` is the one with the point.
 * Set max_distance to limit the search. In the middle of a ball with a radius of
 * 400 voxels, it can take 0.4 s without a limit.
 * Joined solids should overlap. Solids that only touch keep a surface between
 * them.
 * The distance to the surface is measured to an accuracy of 0.02 voxels. Voxels
 * round off sharp edges.
 * Threads can call this at the same time, while none calls a function that takes
 * the model without const. */
int32_t picovdb_closest(const picovdb_model *model, const float point[3],
                        float max_distance, picovdb_hit *out);

/* Return 1, or 0 if there is nothing to undo or redo, or an error. Both end the
 * stroke. */
int32_t picovdb_undo(picovdb_model *model);
int32_t picovdb_redo(picovdb_model *model);

/* Numbers of strokes, 1 for the first one that changes the model. So
 * current - oldest can be undone, and newest - current redone. For an app that
 * keeps its own list of what to undo: a stroke that changes nothing leaves
 * current as it was, and one that goes over the undo limit raises oldest. */
typedef struct {
    uint32_t oldest;  /* the last one that can't be undone any more, or 0 */
    uint32_t current; /* the last one that is done */
    uint32_t newest;  /* the last one that can be redone */
} picovdb_history;

void picovdb_get_history(const picovdb_model *model, picovdb_history *out);

/* The most bytes that steps to undo may take. The oldest go first, once a stroke
 * ends. It is 64 MiB to begin with. */
void picovdb_set_undo_limit(picovdb_model *model, size_t bytes);

/* Lets arrays that are nearly full grow. Returns 1 if one did, and 0 if all have
 * enough room. An array that is full grows in the middle of a stroke,
 * which moves all of it and may take 30 ms. Call this between strokes, when there
 * is time, and that hardly ever happens. The changes have the whole array then. */
int32_t picovdb_make_room(picovdb_model *model);

/* Lets the smooth, move, clay, flatten, and custom brushes and the edits of whole
 * models share their work between threads of the program. They run at most
 * count jobs at a time, such as one for each core. The library starts no
 * threads of its own. With a NULL run, the default, all work is done in the
 * calling thread. The results are the same to the byte. */
void picovdb_set_jobs(picovdb_model *model, picovdb_run run, void *context, uint32_t count);

/* The arrays of a model, which shaders read. Those of further channels follow. */
typedef enum {
    PICOVDB_GRIDS = 0,
    PICOVDB_ROOTS = 1,
    PICOVDB_UPPERS = 2,
    PICOVDB_LOWERS = 3,
    PICOVDB_LEAVES = 4,
    PICOVDB_VALUES = 5 /* and then the colors */
} picovdb_array;

/* Finds the channel of surface voxels with a name, or adds it. New surface gets
 * the bytes in fill: `components` numbers of the value_type. The data is in the
 * order of the surface indices. You can write to it, but such a write isn't part
 * of a step to undo, nor of the changes below. */
int32_t picovdb_channel(picovdb_model *model, const char *name,
                        uint32_t value_type, uint32_t components,
                        const void *fill, uint32_t *out_array);

/* Returns NULL if there is no such array. An array moves when it grows, so ask
 * again after each call that changes the model. */
void *picovdb_get_array(picovdb_model *model, uint32_t array, size_t *out_len);

/* Bytes of an array. */
typedef struct {
    uint32_t array;
    size_t offset;
    size_t len;
} picovdb_range;

/* What changed in the arrays since the last call, to copy to the GPU. At first,
 * and after an array grew, that is all of it. Returns how many ranges there are.
 * If that is `capacity`, there may be more: call again. */
uint32_t picovdb_take_changes(picovdb_model *model, picovdb_range *out,
                              uint32_t capacity);

/* The 128^3 regions whose shape changed since the last call, by their first
 * voxels. At first that is all of them. Returns how many, as above. */
uint32_t picovdb_take_changed_regions(picovdb_model *model, int32_t (*out)[3],
                                      uint32_t capacity);

/* A leaf that the surface passes through, for ray tracing hardware. An array of
 * them serves as the bounding boxes of Metal, Vulkan and Direct3D as it is, with
 * a stride of 32 bytes, and in Metal also as the data of each primitive. */
typedef struct {
    float min[3];   /* the box around the surface in the leaf, in voxels */
    float max[3];
    uint32_t index; /* of the leaf in its array */
    uint32_t pad;   /* 0 */
} picovdb_surface_leaf;

/* Lists the leaves of a region that the surface passes through, and returns how
 * many there are, 4096 at most. The region is given by its first voxel. The list
 * is right until the shape of the region changes, which the call above reports. */
uint32_t picovdb_surface_leaves(const picovdb_model *model,
                                const int32_t region[3],
                                picovdb_surface_leaf out[4096]);

/* Static string, never freed. */
const char *picovdb_error_string(int32_t code);

#ifdef __cplusplus
}
#endif

#endif /* PICOVDB_H */
