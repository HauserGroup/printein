/**
 * <pymol-viewer> — Zero-dependency WebGL2 glTF/GLB viewer with PyMOL mouse controls.
 *
 * Mouse & trackpad controls (PyMOL 3-Button Viewing Mode + macOS/trackpad equivalents):
 *   Left-drag (center)            : Free trackball rotation around screen X / Y axes
 *                                   (no gimbal lock, no polar clamping)
 *   Left-drag (outer rim)         : In-plane roll around screen Z axis
 *   Shift + Left-drag             : In-plane roll around screen Z axis (anywhere)
 *   Middle-drag                   : Translate / pan in screen XY plane
 *   Alt/Option or Cmd + Left-drag : Translate / pan (trackpad / 2-button mouse)
 *   Right-drag (down=in, up=out)  : Zoom (PyMOL MoveZ)
 *   Ctrl + Left-drag              : Zoom (PyMOL 1-button Mac mode)
 *   Scroll wheel / pinch          : Zoom
 *   Middle-click / Double-click   : Center & fit zoom (keeps orientation)
 *   Key 'R'                       : Reset orientation, pan and zoom
 *   Key 'C'                       : Center & fit zoom
 *   Key 'Q' / 'E'                 : Roll counter-clockwise / clockwise
 *   Arrow keys (when focused)     : Step rotate around screen X / Y axes
 *
 * Coordinate convention:
 *   The viewer stores `this._quat` = [x, y, z, w] as the object-to-camera rotation:
 *     p_cam = R(q) * (p_world - center) + (panX, panY, -dist)
 *   Therefore the rows of R(q) are the model-space unit vectors mapping to camera
 *   (+X right, +Y up, +Z toward viewer), and `forward = -row2`.
 *   This decomposes *exactly* into printein/stand.py's `(theta, phi, roll)` angles.
 */

// ---------------------------------------------------------------------------
// Quaternion & 4x4 matrix math (column-major for WebGL)
// ---------------------------------------------------------------------------

function quatIdentity() {
  return [0, 0, 0, 1];
}

function quatNormalize(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

function quatMultiply(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

function quatFromAxisAngle(ax, ay, az, rad) {
  const len = Math.hypot(ax, ay, az);
  if (len < 1e-12 || Math.abs(rad) < 1e-12) return quatIdentity();
  const half = rad * 0.5;
  const s = Math.sin(half) / len;
  return [ax * s, ay * s, az * s, Math.cos(half)];
}

/** Row-major 3x3 rotation matrix from unit quaternion [x, y, z, w]. */
function quatToMat3Rows(q) {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  return [
    1 - 2 * (yy + zz), 2 * (xy - wz),     2 * (xz + wy),
    2 * (xy + wz),     1 - 2 * (xx + zz), 2 * (yz - wx),
    2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (xx + yy),
  ];
}

/** Unit quaternion [x, y, z, w] from an orthonormal row-major 3x3 rotation matrix. */
function mat3RowsToQuat(m) {
  const m00 = m[0], m01 = m[1], m02 = m[2];
  const m10 = m[3], m11 = m[4], m12 = m[5];
  const m20 = m[6], m21 = m[7], m22 = m[8];
  const tr = m00 + m11 + m22;
  let x, y, z, w;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  return quatNormalize([x, y, z, w]);
}

function mat4Identity() {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4FromTRS(t, r, s) {
  const rm = quatToMat3Rows(r);
  const sx = s[0], sy = s[1], sz = s[2];
  return new Float32Array([
    rm[0] * sx, rm[3] * sx, rm[6] * sx, 0,
    rm[1] * sy, rm[4] * sy, rm[7] * sy, 0,
    rm[2] * sz, rm[5] * sz, rm[8] * sz, 0,
    t[0],       t[1],       t[2],       1,
  ]);
}

function mat4Perspective(fovYRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

/** Inverse-transpose upper-left 3x3 (column-major) for transforming normals. */
function mat3NormalFromMat4(m) {
  const a00 = m[0], a01 = m[1], a02 = m[2];
  const a10 = m[4], a11 = m[5], a12 = m[6];
  const a20 = m[8], a21 = m[9], a22 = m[10];
  const b01 = a22 * a11 - a12 * a21;
  const b11 = -a22 * a10 + a12 * a20;
  const b21 = a21 * a10 - a11 * a20;
  let det = a00 * b01 + a01 * b11 + a02 * b21;
  if (Math.abs(det) < 1e-12) {
    return new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  }
  det = 1.0 / det;
  // Transpose of inverse of column-major 3x3 = cofactor matrix / det
  return new Float32Array([
    b01 * det,
    b11 * det,
    b21 * det,
    (-a22 * a01 + a02 * a21) * det,
    (a22 * a00 - a02 * a20) * det,
    (-a21 * a00 + a01 * a20) * det,
    (a12 * a01 - a02 * a11) * det,
    (-a12 * a00 + a02 * a10) * det,
    (a11 * a00 - a01 * a10) * det,
  ]);
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** Mirrors printein/stand.py:view_basis exactly so stand decomposition is exact. */
function standViewBasis(thetaDeg, phiDeg) {
  const th = thetaDeg * Math.PI / 180;
  const ph = phiDeg * Math.PI / 180;
  const px = Math.sin(ph) * Math.sin(th);
  const py = Math.cos(ph);
  const pz = Math.sin(ph) * Math.cos(th);
  const n = Math.hypot(px, py, pz) || 1;
  const fwd = [-px / n, -py / n, -pz / n];
  // cross(fwd, [0, 1, 0]) = [-fwd[2], 0, fwd[0]]
  let right = [-fwd[2], 0, fwd[0]];
  if (Math.hypot(right[0], right[1], right[2]) < 1e-6) {
    right = [Math.cos(th), 0, -Math.sin(th)];
  }
  const rn = Math.hypot(right[0], right[1], right[2]) || 1;
  right = [right[0] / rn, right[1] / rn, right[2] / rn];
  // cross(right, fwd)
  const up = [
    right[1] * fwd[2] - right[2] * fwd[1],
    right[2] * fwd[0] - right[0] * fwd[2],
    right[0] * fwd[1] - right[1] * fwd[0],
  ];
  const un = Math.hypot(up[0], up[1], up[2]) || 1;
  return { right, fwd, up: [up[0] / un, up[1] / un, up[2] / un] };
}

/**
 * Exact decomposition of any orthonormal view frame `{ right, fwd, up }` into
 * `printein/stand.py:stand_rotation`'s `(theta, phi, roll)` degrees.
 */
export function basisToStandAngles(right, fwd, up) {
  const px = -fwd[0], py = -fwd[1], pz = -fwd[2];
  const phiRad = Math.acos(Math.max(-1, Math.min(1, py)));
  const sinPhi = Math.hypot(px, pz);
  const thetaRad = sinPhi > 1e-6 ? Math.atan2(px, pz) : 0;
  const theta = thetaRad * 180 / Math.PI;
  const phi = phiRad * 180 / Math.PI;
  const b0 = standViewBasis(theta, phi);
  const cosR = dot3(right, b0.right);
  const sinR = dot3(right, b0.up);
  const roll = Math.atan2(sinR, cosR) * 180 / Math.PI;
  return { theta, phi, roll };
}

// ---------------------------------------------------------------------------
// Minimal, spec-compliant glTF 2.0 binary (.glb) loader
// ---------------------------------------------------------------------------

const TYPE_COUNTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };
const COMP_SIZES = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };

function decodeDataUri(uri) {
  const comma = uri.indexOf(',');
  const raw = atob(uri.slice(comma + 1));
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

function readAccessor(gltf, buffers, accIndex, forceFloat = false) {
  const acc = gltf.accessors[accIndex];
  const count = acc.count;
  const nComp = TYPE_COUNTS[acc.type];
  const cType = acc.componentType;
  const cSize = COMP_SIZES[cType];
  const total = count * nComp;

  if (acc.bufferView === undefined) {
    return forceFloat ? new Float32Array(total) : new Uint32Array(total);
  }

  const bv = gltf.bufferViews[acc.bufferView];
  const buf = buffers[bv.buffer || 0];
  const baseOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const stride = bv.byteStride || (nComp * cSize);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const normalized = !!acc.normalized;

  const out = forceFloat ? new Float32Array(total)
    : (cType === 5126 ? new Float32Array(total) : new Uint32Array(total));

  let normScale = 1;
  if (normalized) {
    if (cType === 5121) normScale = 1 / 255;
    else if (cType === 5123) normScale = 1 / 65535;
    else if (cType === 5120) normScale = 1 / 127;
    else if (cType === 5122) normScale = 1 / 32767;
  }

  // Fast path for tightly packed aligned Float32
  if (cType === 5126 && stride === nComp * 4 && ((buf.byteOffset + baseOffset) & 3) === 0) {
    return new Float32Array(buf.buffer, buf.byteOffset + baseOffset, total);
  }

  let k = 0;
  for (let i = 0; i < count; i++) {
    const row = baseOffset + i * stride;
    for (let j = 0; j < nComp; j++) {
      const off = row + j * cSize;
      let v;
      switch (cType) {
        case 5126: v = dv.getFloat32(off, true); break;
        case 5125: v = dv.getUint32(off, true); break;
        case 5123: v = dv.getUint16(off, true); break;
        case 5121: v = dv.getUint8(off); break;
        case 5122: v = dv.getInt16(off, true); break;
        case 5120: v = dv.getInt8(off); break;
        default: v = 0;
      }
      if (normalized) {
        v = v * normScale;
        if (cType === 5120 || cType === 5122) v = Math.max(-1, v);
      }
      out[k++] = v;
    }
  }
  return out;
}

function computeNormals(positions, indices) {
  const nVerts = positions.length / 3;
  const normals = new Float32Array(positions.length);
  const nTris = indices ? indices.length / 3 : nVerts / 3;

  for (let t = 0; t < nTris; t++) {
    const i0 = indices ? indices[t * 3] : t * 3;
    const i1 = indices ? indices[t * 3 + 1] : t * 3 + 1;
    const i2 = indices ? indices[t * 3 + 2] : t * 3 + 2;

    const x0 = positions[i0 * 3], y0 = positions[i0 * 3 + 1], z0 = positions[i0 * 3 + 2];
    const ux = positions[i1 * 3] - x0, uy = positions[i1 * 3 + 1] - y0, uz = positions[i1 * 3 + 2] - z0;
    const vx = positions[i2 * 3] - x0, vy = positions[i2 * 3 + 1] - y0, vz = positions[i2 * 3 + 2] - z0;

    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;

    normals[i0 * 3] += nx; normals[i0 * 3 + 1] += ny; normals[i0 * 3 + 2] += nz;
    normals[i1 * 3] += nx; normals[i1 * 3 + 1] += ny; normals[i1 * 3 + 2] += nz;
    normals[i2 * 3] += nx; normals[i2 * 3 + 1] += ny; normals[i2 * 3 + 2] += nz;
  }

  for (let i = 0; i < nVerts; i++) {
    const nx = normals[i * 3], ny = normals[i * 3 + 1], nz = normals[i * 3 + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      normals[i * 3] = nx / len;
      normals[i * 3 + 1] = ny / len;
      normals[i * 3 + 2] = nz / len;
    } else {
      normals[i * 3 + 1] = 1;
    }
  }
  return normals;
}

function parseGLB(arrayBuffer) {
  const dv = new DataView(arrayBuffer);
  if (arrayBuffer.byteLength < 12 || dv.getUint32(0, true) !== 0x46546C67) {
    throw new Error('Not a valid GLB binary file');
  }
  const version = dv.getUint32(4, true);
  if (version !== 2) {
    throw new Error(`Unsupported glTF version ${version}`);
  }

  let gltf = null;
  let binChunk = null;
  let offset = 12;
  while (offset + 8 <= arrayBuffer.byteLength) {
    const chunkLen = dv.getUint32(offset, true);
    const chunkType = dv.getUint32(offset + 4, true);
    offset += 8;
    if (chunkType === 0x4E4F534A) {
      const jsonBytes = new Uint8Array(arrayBuffer, offset, chunkLen);
      gltf = JSON.parse(new TextDecoder('utf-8').decode(jsonBytes));
    } else if (chunkType === 0x004E4942) {
      binChunk = new Uint8Array(arrayBuffer, offset, chunkLen);
    }
    offset += chunkLen;
  }
  if (!gltf) throw new Error('GLB missing JSON chunk');

  const buffers = (gltf.buffers || []).map((b, idx) => {
    if (!b.uri && idx === 0 && binChunk) return binChunk;
    if (b.uri && b.uri.startsWith('data:')) return decodeDataUri(b.uri);
    return binChunk || new Uint8Array(0);
  });
  if (!buffers.length && binChunk) buffers.push(binChunk);

  const primitives = [];
  const bMin = [Infinity, Infinity, Infinity];
  const bMax = [-Infinity, -Infinity, -Infinity];

  function visitNode(nodeIdx, parentMat) {
    const node = gltf.nodes[nodeIdx];
    if (!node) return;
    let localMat;
    if (node.matrix) {
      localMat = new Float32Array(node.matrix);
    } else {
      localMat = mat4FromTRS(
        node.translation || [0, 0, 0],
        node.rotation || [0, 0, 0, 1],
        node.scale || [1, 1, 1],
      );
    }
    const worldMat = mat4Multiply(parentMat, localMat);

    if (node.mesh !== undefined) {
      const mesh = gltf.meshes[node.mesh];
      for (const prim of (mesh.primitives || [])) {
        const mode = prim.mode === undefined ? 4 : prim.mode;
        if (mode !== 4) continue; // triangles only
        const attrs = prim.attributes || {};
        if (attrs.POSITION === undefined) continue;

        const positions = readAccessor(gltf, buffers, attrs.POSITION, true);
        const indices = prim.indices !== undefined
          ? readAccessor(gltf, buffers, prim.indices, false)
          : null;
        const normals = attrs.NORMAL !== undefined
          ? readAccessor(gltf, buffers, attrs.NORMAL, true)
          : computeNormals(positions, indices);

        let colors = null;
        if (attrs.COLOR_0 !== undefined) {
          const rawCol = readAccessor(gltf, buffers, attrs.COLOR_0, true);
          const acc = gltf.accessors[attrs.COLOR_0];
          if (acc.type === 'VEC4') {
            colors = rawCol;
          } else if (acc.type === 'VEC3') {
            const n = rawCol.length / 3;
            colors = new Float32Array(n * 4);
            for (let i = 0; i < n; i++) {
              colors[i * 4] = rawCol[i * 3];
              colors[i * 4 + 1] = rawCol[i * 3 + 1];
              colors[i * 4 + 2] = rawCol[i * 3 + 2];
              colors[i * 4 + 3] = 1.0;
            }
          }
        }

        const mat = prim.material !== undefined ? gltf.materials[prim.material] : null;
        const pbr = (mat && mat.pbrMetallicRoughness) || {};
        const baseColor = pbr.baseColorFactor
          ? pbr.baseColorFactor.slice(0, 4)
          : (colors ? [1, 1, 1, 1] : [0.76, 0.79, 0.82, 1]);
        const roughness = pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 0.48;
        const metallic = pbr.metallicFactor !== undefined ? pbr.metallicFactor : 0.04;

        // Expand world-space AABB
        const m = worldMat;
        for (let i = 0; i < positions.length; i += 3) {
          const x = positions[i], y = positions[i + 1], z = positions[i + 2];
          const wx = m[0] * x + m[4] * y + m[8] * z + m[12];
          const wy = m[1] * x + m[5] * y + m[9] * z + m[13];
          const wz = m[2] * x + m[6] * y + m[10] * z + m[14];
          if (wx < bMin[0]) bMin[0] = wx;
          if (wy < bMin[1]) bMin[1] = wy;
          if (wz < bMin[2]) bMin[2] = wz;
          if (wx > bMax[0]) bMax[0] = wx;
          if (wy > bMax[1]) bMax[1] = wy;
          if (wz > bMax[2]) bMax[2] = wz;
        }

        primitives.push({
          positions, normals, colors, indices,
          worldMat, baseColor, roughness, metallic,
          vertexCount: positions.length / 3,
          indexCount: indices ? indices.length : 0,
        });
      }
    }

    for (const child of (node.children || [])) {
      visitNode(child, worldMat);
    }
  }

  const sceneIdx = gltf.scene || 0;
  const roots = (gltf.scenes && gltf.scenes[sceneIdx] && gltf.scenes[sceneIdx].nodes)
    || (gltf.nodes ? gltf.nodes.map((_, i) => i) : []);
  const ident = mat4Identity();
  for (const r of roots) visitNode(r, ident);

  if (!primitives.length || !isFinite(bMin[0])) {
    return { primitives: [], center: [0, 0, 0], radius: 1 };
  }

  const center = [
    0.5 * (bMin[0] + bMax[0]),
    0.5 * (bMin[1] + bMax[1]),
    0.5 * (bMin[2] + bMax[2]),
  ];

  // Tight bounding sphere radius around center
  let r2 = 0;
  for (const p of primitives) {
    const pos = p.positions, m = p.worldMat;
    for (let i = 0; i < pos.length; i += 3) {
      const x = pos[i], y = pos[i + 1], z = pos[i + 2];
      const dx = m[0] * x + m[4] * y + m[8] * z + m[12] - center[0];
      const dy = m[1] * x + m[5] * y + m[9] * z + m[13] - center[1];
      const dz = m[2] * x + m[6] * y + m[10] * z + m[14] - center[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > r2) r2 = d2;
    }
  }
  return { primitives, center, radius: Math.max(Math.sqrt(r2), 1e-3) };
}

// ---------------------------------------------------------------------------
// WebGL2 Shaders (PyMOL-inspired camera-space 3-point + hemisphere shading)
// ---------------------------------------------------------------------------

const VERT_SRC = `#version 300 es
precision highp float;

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec4 a_color;

uniform mat4 u_modelView;
uniform mat4 u_projection;
uniform mat3 u_normalMatrix;
uniform float u_hasVertexColor;

out vec3 v_normal;
out vec3 v_viewPos;
out vec4 v_color;

void main() {
  vec4 viewPos = u_modelView * vec4(a_position, 1.0);
  v_viewPos = viewPos.xyz;
  v_normal = u_normalMatrix * a_normal;
  v_color = mix(vec4(1.0), a_color, u_hasVertexColor);
  gl_Position = u_projection * viewPos;
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;

in vec3 v_normal;
in vec3 v_viewPos;
in vec4 v_color;

uniform vec4 u_baseColor;
uniform float u_roughness;
uniform float u_metallic;
uniform vec2 u_depthRange;

out vec4 outColor;

void main() {
  vec3 N = normalize(v_normal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(-v_viewPos);

  vec4 matCol = u_baseColor * v_color;
  vec3 albedo = matCol.rgb;

  // Camera-space three-point molecular lighting (moves with camera, like PyMOL)
  vec3 L1 = normalize(vec3(-0.36, 0.62, 0.78));  // key: upper-left-front
  vec3 L2 = normalize(vec3(0.68, -0.22, 0.48));  // fill: lower-right-front
  vec3 L3 = normalize(vec3(0.12, 0.50, -0.84));  // rim/back

  // Softly wrapped diffuse on key keeps crevices legible without harsh black bands
  float ndl1 = max(dot(N, L1), 0.0);
  float wrap1 = clamp((dot(N, L1) + 0.14) / 1.14, 0.0, 1.0);
  float ndl2 = max(dot(N, L2), 0.0);
  float ndl3 = max(dot(N, L3), 0.0);

  // Subtle hemisphere ambient
  vec3 hemi = mix(vec3(0.16, 0.17, 0.19), vec3(0.28, 0.29, 0.31), N.y * 0.5 + 0.5);

  vec3 diffuse = albedo * (hemi + vec3(0.86) * wrap1 + vec3(0.30) * ndl2 + vec3(0.16) * ndl3);

  // Crisp satin specular highlight (reads like 3D-printed PLA / PyMOL surface)
  float rough = clamp(u_roughness, 0.18, 0.92);
  float shininess = mix(72.0, 14.0, rough);
  vec3 H1 = normalize(L1 + V);
  float spec1 = pow(max(dot(N, H1), 0.0), shininess) * ndl1;
  vec3 H2 = normalize(L2 + V);
  float spec2 = pow(max(dot(N, H2), 0.0), shininess * 0.6) * ndl2;

  vec3 specTint = mix(vec3(1.0), albedo, u_metallic * 0.7);
  float specStrength = mix(0.22, 0.06, rough);
  vec3 specular = specTint * (spec1 * specStrength + spec2 * specStrength * 0.35);

  // Gentle grazing rim so chain boundaries separate clearly
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  vec3 rim = mix(albedo, vec3(1.0), 0.35) * fresnel * 0.09;

  // Very subtle PyMOL-like depth cueing (foreground pops slightly over rear)
  float depthT = clamp((-v_viewPos.z - u_depthRange.x) / max(u_depthRange.y - u_depthRange.x, 1e-3), 0.0, 1.0);
  float depthCue = 1.0 - 0.10 * depthT;

  vec3 col = (diffuse + specular + rim) * depthCue;

  // Soft highlight rolloff (preserves midtone filament colours accurately)
  col = col / (1.0 + max(col - vec3(0.86), vec3(0.0)) * 0.55);

  // Linear -> sRGB
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  outColor = vec4(col, clamp(matCol.a, 0.0, 1.0));
}
`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error: ${info}`);
  }
  return sh;
}

function createProgram(gl, vertSrc, fragSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${info}`);
  }
  return prog;
}

// ---------------------------------------------------------------------------
// <pymol-viewer> Custom Element
// ---------------------------------------------------------------------------

// Default three-quarter view: theta=0, phi=75 deg (looking slightly down from +Z)
const DEFAULT_QUAT = quatFromAxisAngle(1, 0, 0, 15 * Math.PI / 180);
const FOV_DEG = 32;
const FOV_RAD = FOV_DEG * Math.PI / 180;
const RIM_RATIO = 0.42; // outer rim fraction of min(w, h) for PyMOL Z-roll

export class PymolViewerElement extends HTMLElement {
  static get observedAttributes() {
    return ['src', 'camera-controls'];
  }

  constructor() {
    super();
    this._shadow = this.attachShadow({ mode: 'open' });
    this._shadow.innerHTML = `
      <style>
        :host {
          display: block;
          position: relative;
          width: 100%;
          height: 100%;
          user-select: none;
          -webkit-user-select: none;
          touch-action: none;
          outline: none;
        }
        canvas {
          display: block;
          width: 100%;
          height: 100%;
          cursor: grab;
        }
        :host(.dragging) canvas { cursor: grabbing; }
        :host(.panning) canvas { cursor: move; }
        :host(.zooming) canvas { cursor: ns-resize; }
        :host(.rolling) canvas { cursor: alias; }
        :host(.locked) canvas { cursor: default; }
        .rim-guide {
          position: absolute;
          left: 50%;
          top: 50%;
          transform: translate(-50%, -50%);
          border-radius: 50%;
          border: 1.5px dashed rgba(128, 140, 152, 0.42);
          pointer-events: none;
          opacity: 0;
          transition: opacity 0.14s ease;
        }
        :host(.rolling) .rim-guide { opacity: 1; }
      </style>
      <canvas part="canvas"></canvas>
      <div class="rim-guide" aria-hidden="true"></div>
    `;

    this._canvas = this._shadow.querySelector('canvas');
    this._rimGuide = this._shadow.querySelector('.rim-guide');
    this._gl = null;
    this._prog = null;
    this._u = null;
    this._gpuMeshes = [];

    this._center = [0, 0, 0];
    this._radius = 1;
    this._fitDist = 4;

    this._quat = DEFAULT_QUAT.slice();
    this._dist = 4;
    this._panX = 0;
    this._panY = 0;

    this._loadedSrc = null;
    this._loadingSrc = null;
    this._loadSeq = 0;
    this._loadAbort = null;
    this._raf = 0;
    this._dirty = true;

    // Pointer state
    this._pointers = new Map();
    this._mode = null; // 'rotXY' | 'rotZ' | 'pan' | 'zoom' | 'pinch'
    this._dragMoved = false;
    this._downX = 0;
    this._downY = 0;
    this._lastX = 0;
    this._lastY = 0;
    this._pinchPrev = null;

    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerMove = this._onPointerMove.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);
    this._onWheel = this._onWheel.bind(this);
    this._onContextMenu = this._onContextMenu.bind(this);
    this._onDblClick = this._onDblClick.bind(this);
    this._onKeyDown = this._onKeyDown.bind(this);
    this._onResize = this._onResize.bind(this);
  }

  connectedCallback() {
    if (!this.hasAttribute('tabindex')) this.setAttribute('tabindex', '0');
    this._initGL();
    this._syncInteractiveClass();

    const c = this._canvas;
    c.addEventListener('pointerdown', this._onPointerDown);
    c.addEventListener('pointermove', this._onPointerMove);
    c.addEventListener('pointerup', this._onPointerUp);
    c.addEventListener('pointercancel', this._onPointerUp);
    c.addEventListener('wheel', this._onWheel, { passive: false });
    c.addEventListener('contextmenu', this._onContextMenu);
    c.addEventListener('dblclick', this._onDblClick);
    this.addEventListener('keydown', this._onKeyDown);

    this._ro = new ResizeObserver(this._onResize);
    this._ro.observe(this);
    this._onResize();

    const initialSrc = this.getAttribute('src');
    if (initialSrc) this._loadUrl(initialSrc);
  }

  disconnectedCallback() {
    if (this._ro) { this._ro.disconnect(); this._ro = null; }
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = 0; }
    if (this._loadAbort) { this._loadAbort.abort(); this._loadAbort = null; }
    const c = this._canvas;
    c.removeEventListener('pointerdown', this._onPointerDown);
    c.removeEventListener('pointermove', this._onPointerMove);
    c.removeEventListener('pointerup', this._onPointerUp);
    c.removeEventListener('pointercancel', this._onPointerUp);
    c.removeEventListener('wheel', this._onWheel);
    c.removeEventListener('contextmenu', this._onContextMenu);
    c.removeEventListener('dblclick', this._onDblClick);
    this.removeEventListener('keydown', this._onKeyDown);
    this._clearMeshes();
  }

  attributeChangedCallback(name, oldVal, newVal) {
    if (name === 'camera-controls') {
      this._syncInteractiveClass();
    } else if (name === 'src' && newVal !== oldVal) {
      if (newVal) this._loadUrl(newVal);
      else this._clearMeshes();
    }
  }

  get interactive() {
    return this.hasAttribute('camera-controls');
  }

  _syncInteractiveClass() {
    this.classList.toggle('locked', !this.interactive);
    if (!this.interactive) {
      this._mode = null;
      this._pointers.clear();
      this._setCursorMode(null);
    }
  }

  _setCursorMode(mode) {
    this.classList.toggle('dragging', mode === 'rotXY');
    this.classList.toggle('rolling', mode === 'rotZ');
    this.classList.toggle('panning', mode === 'pan');
    this.classList.toggle('zooming', mode === 'zoom');
  }

  _initGL() {
    if (this._gl) return;
    const gl = this._canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      depth: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      console.error('pymol-viewer: WebGL2 not available');
      return;
    }
    this._gl = gl;
    this._prog = createProgram(gl, VERT_SRC, FRAG_SRC);
    this._u = {
      modelView: gl.getUniformLocation(this._prog, 'u_modelView'),
      projection: gl.getUniformLocation(this._prog, 'u_projection'),
      normalMatrix: gl.getUniformLocation(this._prog, 'u_normalMatrix'),
      hasVertexColor: gl.getUniformLocation(this._prog, 'u_hasVertexColor'),
      baseColor: gl.getUniformLocation(this._prog, 'u_baseColor'),
      roughness: gl.getUniformLocation(this._prog, 'u_roughness'),
      metallic: gl.getUniformLocation(this._prog, 'u_metallic'),
      depthRange: gl.getUniformLocation(this._prog, 'u_depthRange'),
    };
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE); // double-sided lighting in shader
    gl.clearColor(0, 0, 0, 0);
  }

  _clearMeshes() {
    const gl = this._gl;
    if (gl) {
      for (const m of this._gpuMeshes) {
        if (m.vao) gl.deleteVertexArray(m.vao);
        if (m.posBuf) gl.deleteBuffer(m.posBuf);
        if (m.normBuf) gl.deleteBuffer(m.normBuf);
        if (m.colBuf) gl.deleteBuffer(m.colBuf);
        if (m.idxBuf) gl.deleteBuffer(m.idxBuf);
      }
    }
    this._gpuMeshes = [];
  }

  _uploadScene(scene) {
    this._clearMeshes();
    const gl = this._gl;
    if (!gl) return;

    this._center = scene.center;
    this._radius = scene.radius;

    for (const p of scene.primitives) {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);

      const posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, p.positions, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      const normBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
      gl.bufferData(gl.ARRAY_BUFFER, p.normals, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

      let colBuf = null;
      if (p.colors) {
        colBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
        gl.bufferData(gl.ARRAY_BUFFER, p.colors, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);
      } else {
        gl.disableVertexAttribArray(2);
        gl.vertexAttrib4f(2, 1, 1, 1, 1);
      }

      let idxBuf = null;
      if (p.indices) {
        idxBuf = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, p.indices, gl.STATIC_DRAW);
      }

      gl.bindVertexArray(null);

      this._gpuMeshes.push({
        vao, posBuf, normBuf, colBuf, idxBuf,
        worldMat: p.worldMat,
        baseColor: p.baseColor,
        roughness: p.roughness,
        metallic: p.metallic,
        hasVertexColor: p.colors ? 1.0 : 0.0,
        vertexCount: p.vertexCount,
        indexCount: p.indexCount,
      });
    }

    this._updateFitDistance();
  }

  _updateFitDistance() {
    const rect = this._canvas.getBoundingClientRect();
    const w = Math.max(1, rect.width || this.clientWidth || 640);
    const h = Math.max(1, rect.height || this.clientHeight || 480);
    const aspect = w / h;
    const halfFov = FOV_RAD * 0.5;
    const effHalfFov = aspect < 1 ? Math.atan(Math.tan(halfFov) * aspect) : halfFov;
    this._fitDist = (this._radius / Math.sin(effHalfFov)) * 1.12;
  }

  async _loadUrl(url) {
    // If the exact same URL is already loaded (e.g. showEarlyModel -> applyResult),
    // keep the user's current camera angle intact and still notify listeners.
    if (url === this._loadedSrc && this._gpuMeshes.length) {
      this._scheduleRender();
      this.dispatchEvent(new CustomEvent('load'));
      return;
    }
    if (url === this._loadingSrc) return;

    if (this._loadAbort) this._loadAbort.abort();
    const abort = new AbortController();
    this._loadAbort = abort;
    this._loadingSrc = url;
    const seq = ++this._loadSeq;

    try {
      const res = await fetch(url, { signal: abort.signal });
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
      const buf = await res.arrayBuffer();
      if (seq !== this._loadSeq) return;
      const scene = parseGLB(buf);
      this._initGL();
      this._uploadScene(scene);
      this._loadedSrc = url;
      this._loadingSrc = null;

      // Reset camera cleanly for a newly loaded structure
      this._quat = DEFAULT_QUAT.slice();
      this._panX = 0;
      this._panY = 0;
      this._dist = this._fitDist;
      this._onResize();
      this._emitCameraChange();
      this.dispatchEvent(new CustomEvent('load'));
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (seq === this._loadSeq) this._loadingSrc = null;
      console.error('pymol-viewer failed to load GLB:', err);
      this.dispatchEvent(new CustomEvent('error', { detail: err }));
    }
  }

  _onResize() {
    const rect = this._canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pw = Math.max(1, Math.round(w * dpr));
    const ph = Math.max(1, Math.round(h * dpr));
    if (this._canvas.width !== pw || this._canvas.height !== ph) {
      this._canvas.width = pw;
      this._canvas.height = ph;
    }
    const rimDiam = Math.round(Math.min(w, h) * RIM_RATIO * 2);
    if (this._rimGuide) {
      this._rimGuide.style.width = `${rimDiam}px`;
      this._rimGuide.style.height = `${rimDiam}px`;
    }
    if (this._gpuMeshes.length) {
      const prevFit = this._fitDist || 1;
      const ratio = this._dist / prevFit;
      this._updateFitDistance();
      this._dist = this._fitDist * ratio;
    }
    this._scheduleRender();
  }

  // -------------------------------------------------------------------------
  // Public API (view queries, stand integration, camera controls)
  // -------------------------------------------------------------------------

  /** Model-space orthonormal camera frame `{ right, fwd, up }`. */
  getViewBasis() {
    const m = quatToMat3Rows(this._quat);
    return {
      right: [m[0], m[1], m[2]],
      up:    [m[3], m[4], m[5]],
      fwd:   [-m[6], -m[7], -m[8]],
    };
  }

  /**
   * Exact `{ theta, phi, roll }` in degrees matching `printein/stand.py:stand_rotation`.
   */
  getStandAngles() {
    const b = this.getViewBasis();
    return basisToStandAngles(b.right, b.fwd, b.up);
  }

  /** Compatibility helper returning `{ theta, phi, radius }` in radians. */
  getCameraOrbit() {
    const a = this.getStandAngles();
    return {
      theta: a.theta * Math.PI / 180,
      phi: a.phi * Math.PI / 180,
      radius: this._dist,
    };
  }

  /**
   * Roll the current view in place around the screen Z axis.
   * Positive `deg` rotates the picture clockwise on screen (matching stand.py).
   */
  rollBy(deg) {
    if (!deg) return;
    const dq = quatFromAxisAngle(0, 0, 1, -deg * Math.PI / 180);
    this._quat = quatNormalize(quatMultiply(dq, this._quat));
    this._scheduleRender();
    this._emitCameraChange();
  }

  /** Rotate around screen X (pitch) or Y (yaw) by degrees. */
  rotateScreen(pitchDeg, yawDeg) {
    if (yawDeg) {
      this._quat = quatNormalize(quatMultiply(
        quatFromAxisAngle(0, 1, 0, yawDeg * Math.PI / 180), this._quat));
    }
    if (pitchDeg) {
      this._quat = quatNormalize(quatMultiply(
        quatFromAxisAngle(1, 0, 0, pitchDeg * Math.PI / 180), this._quat));
    }
    this._scheduleRender();
    this._emitCameraChange();
  }

  /** Center and fit zoom without changing orientation. */
  centerView() {
    this._updateFitDistance();
    this._panX = 0;
    this._panY = 0;
    this._dist = this._fitDist;
    this._scheduleRender();
    this._emitCameraChange();
  }

  /** Reset orientation, pan, and zoom to the initial view. */
  resetView() {
    this._updateFitDistance();
    this._quat = DEFAULT_QUAT.slice();
    this._panX = 0;
    this._panY = 0;
    this._dist = this._fitDist;
    this._scheduleRender();
    this._emitCameraChange();
  }

  /**
   * Snap camera to look along a model axis ('X', 'Y', or 'Z').
   * Clicking the axis you are already looking down flips to the opposite side.
   */
  snapAxis(axis) {
    if (!this.interactive) return;
    const b = this.getViewBasis();
    let targetBack, targetUp;
    if (axis === 'X') {
      const alreadyPos = b.fwd[0] < -0.98; // currently looking from +X toward origin
      targetBack = alreadyPos ? [-1, 0, 0] : [1, 0, 0];
      targetUp = [0, 1, 0];
    } else if (axis === 'Y') {
      const alreadyPos = b.fwd[1] < -0.98;
      targetBack = alreadyPos ? [0, -1, 0] : [0, 1, 0];
      targetUp = alreadyPos ? [0, 0, 1] : [0, 0, -1];
    } else {
      const alreadyPos = b.fwd[2] < -0.98;
      targetBack = alreadyPos ? [0, 0, -1] : [0, 0, 1];
      targetUp = [0, 1, 0];
    }
    // right = cross(up, back)
    const r = [
      targetUp[1] * targetBack[2] - targetUp[2] * targetBack[1],
      targetUp[2] * targetBack[0] - targetUp[0] * targetBack[2],
      targetUp[0] * targetBack[1] - targetUp[1] * targetBack[0],
    ];
    this._quat = mat3RowsToQuat([
      r[0], r[1], r[2],
      targetUp[0], targetUp[1], targetUp[2],
      targetBack[0], targetBack[1], targetBack[2],
    ]);
    this._scheduleRender();
    this._emitCameraChange();
  }

  /** Synchronous PNG readback for the display-stand sketch snapshot. */
  toDataURL(type = 'image/png', quality) {
    this._render();
    return this._canvas.toDataURL(type, quality);
  }

  updateFraming() {
    this._updateFitDistance();
    this._scheduleRender();
  }

  getDebugState() {
    return {
      interactive: this.interactive,
      loadedSrc: this._loadedSrc,
      meshes: this._gpuMeshes.length,
      angles: this.getStandAngles(),
      dist: Number(this._dist.toFixed(2)),
      pan: [Number(this._panX.toFixed(2)), Number(this._panY.toFixed(2))],
    };
  }

  // -------------------------------------------------------------------------
  // PyMOL Mouse, Wheel, Touch & Keyboard handlers
  // -------------------------------------------------------------------------

  _emitCameraChange() {
    this.dispatchEvent(new CustomEvent('camera-change'));
  }

  _classifyPointerMode(e) {
    // Middle button -> Pan (PyMOL Move)
    if (e.button === 1) return 'pan';
    // Right button -> Zoom (PyMOL MoveZ)
    if (e.button === 2) return 'zoom';
    // Left button (or touch)
    if (e.altKey || e.metaKey) return 'pan';
    if (e.ctrlKey) return 'zoom';
    if (e.shiftKey) return 'rotZ';

    // PyMOL trackball rim: dragging outside the central circle rolls around Z
    const rect = this._canvas.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const rimR = Math.min(rect.width, rect.height) * RIM_RATIO;
    const distFromCenter = Math.hypot(e.clientX - cx, e.clientY - cy);
    return distFromCenter > rimR ? 'rotZ' : 'rotXY';
  }

  _onContextMenu(e) {
    e.preventDefault();
  }

  _onDblClick(e) {
    if (!this.interactive) return;
    e.preventDefault();
    this.centerView();
  }

  _onPointerDown(e) {
    if (!this.interactive) return;
    if (e.button === 1 || e.button === 2) e.preventDefault();
    this._canvas.setPointerCapture(e.pointerId);
    this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button });

    if (this._pointers.size === 1) {
      this._mode = this._classifyPointerMode(e);
      this._dragMoved = false;
      this._downX = e.clientX;
      this._downY = e.clientY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this._setCursorMode(this._mode);
    } else if (this._pointers.size === 2) {
      // Two-finger touch: pinch zoom + pan + twist roll
      this._mode = 'pinch';
      this._setCursorMode(null);
      this._pinchPrev = this._measurePinch();
    }
  }

  _measurePinch() {
    const pts = Array.from(this._pointers.values());
    const dx = pts[1].x - pts[0].x;
    const dy = pts[1].y - pts[0].y;
    return {
      cx: 0.5 * (pts[0].x + pts[1].x),
      cy: 0.5 * (pts[0].y + pts[1].y),
      dist: Math.max(1, Math.hypot(dx, dy)),
      angle: Math.atan2(dy, dx),
    };
  }

  _onPointerMove(e) {
    if (!this.interactive || !this._pointers.has(e.pointerId)) return;
    this._pointers.set(e.pointerId, {
      x: e.clientX,
      y: e.clientY,
      button: this._pointers.get(e.pointerId).button,
    });

    const rect = this._canvas.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);

    if (this._mode === 'pinch' && this._pointers.size === 2) {
      const cur = this._measurePinch();
      const prev = this._pinchPrev;
      if (prev) {
        // Pan
        const worldPerPx = (2 * this._dist * Math.tan(FOV_RAD * 0.5)) / h;
        this._panX += (cur.cx - prev.cx) * worldPerPx;
        this._panY -= (cur.cy - prev.cy) * worldPerPx;
        // Zoom
        const scale = prev.dist / cur.dist;
        this._setDist(this._dist * scale);
        // Twist Z-roll
        let dA = cur.angle - prev.angle;
        if (dA > Math.PI) dA -= 2 * Math.PI;
        if (dA < -Math.PI) dA += 2 * Math.PI;
        if (Math.abs(dA) > 1e-4) {
          this._quat = quatNormalize(quatMultiply(quatFromAxisAngle(0, 0, 1, -dA), this._quat));
        }
        this._scheduleRender();
        this._emitCameraChange();
      }
      this._pinchPrev = cur;
      return;
    }

    if (this._pointers.size !== 1) return;

    const dx = e.clientX - this._lastX;
    const dy = e.clientY - this._lastY;
    if (Math.hypot(e.clientX - this._downX, e.clientY - this._downY) > 4) {
      this._dragMoved = true;
    }

    if (this._mode === 'rotXY') {
      const len = Math.hypot(dx, dy);
      if (len > 0) {
        // Pure screen-space trackball: horizontal drag rotates around screen vertical (Y),
        // vertical drag rotates around screen horizontal (X), diagonal around perpendicular.
        const speed = Math.PI / (0.45 * Math.min(w, h));
        const dq = quatFromAxisAngle(dy / len, dx / len, 0, len * speed);
        this._quat = quatNormalize(quatMultiply(dq, this._quat));
        this._scheduleRender();
        this._emitCameraChange();
      }
    } else if (this._mode === 'rotZ') {
      const cx = rect.left + w * 0.5;
      const cy = rect.top + h * 0.5;
      const a1 = Math.atan2(this._lastY - cy, this._lastX - cx);
      const a2 = Math.atan2(e.clientY - cy, e.clientX - cx);
      let dA = a2 - a1;
      if (dA > Math.PI) dA -= 2 * Math.PI;
      if (dA < -Math.PI) dA += 2 * Math.PI;
      if (Math.abs(dA) > 1e-5) {
        const dq = quatFromAxisAngle(0, 0, 1, -dA);
        this._quat = quatNormalize(quatMultiply(dq, this._quat));
        this._scheduleRender();
        this._emitCameraChange();
      }
    } else if (this._mode === 'pan') {
      const worldPerPx = (2 * this._dist * Math.tan(FOV_RAD * 0.5)) / h;
      this._panX += dx * worldPerPx;
      this._panY -= dy * worldPerPx;
      this._scheduleRender();
    } else if (this._mode === 'zoom') {
      // PyMOL MoveZ: right-drag DOWN zooms IN, right-drag UP zooms OUT
      this._setDist(this._dist * Math.exp(-dy * 0.008));
      this._scheduleRender();
    }

    this._lastX = e.clientX;
    this._lastY = e.clientY;
  }

  _onPointerUp(e) {
    const info = this._pointers.get(e.pointerId);
    this._pointers.delete(e.pointerId);
    try { this._canvas.releasePointerCapture(e.pointerId); } catch (_) {}

    // PyMOL middle-click (without dragging) centers the view
    if (info && info.button === 1 && !this._dragMoved && this.interactive) {
      this.centerView();
    }

    if (this._pointers.size === 0) {
      this._mode = null;
      this._pinchPrev = null;
      this._setCursorMode(null);
    } else if (this._pointers.size === 1) {
      const [rem] = this._pointers.values();
      this._lastX = rem.x;
      this._lastY = rem.y;
      this._mode = 'rotXY';
      this._setCursorMode(this._mode);
    }
  }

  _onWheel(e) {
    if (!this.interactive) return;
    e.preventDefault();
    let dy = e.deltaY;
    if (e.deltaMode === 1) dy *= 24;
    else if (e.deltaMode === 2) dy *= 240;
    const scale = e.ctrlKey ? 0.006 : 0.0016; // trackpad pinch sets ctrlKey
    this._setDist(this._dist * Math.exp(dy * scale));
    this._scheduleRender();
  }

  _onKeyDown(e) {
    if (!this.interactive) return;
    const step = e.shiftKey ? 5 : 15;
    if (e.key === 'ArrowLeft') { e.preventDefault(); this.rotateScreen(0, -step); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); this.rotateScreen(0, step); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); this.rotateScreen(-step, 0); }
    else if (e.key === 'ArrowDown') { e.preventDefault(); this.rotateScreen(step, 0); }
    else if (e.key === 'q' || e.key === 'Q') { e.preventDefault(); this.rollBy(-step); }
    else if (e.key === 'e' || e.key === 'E') { e.preventDefault(); this.rollBy(step); }
    else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); this.resetView(); }
    else if (e.key === 'c' || e.key === 'C') { e.preventDefault(); this.centerView(); }
  }

  _setDist(d) {
    const minD = Math.max(0.1, this._radius * 0.15);
    const maxD = Math.max(20, this._radius * 24.0);
    this._dist = Math.max(minD, Math.min(maxD, d));
  }

  // -------------------------------------------------------------------------
  // Rendering
  // -------------------------------------------------------------------------

  _scheduleRender() {
    this._dirty = true;
    if (!this._raf) {
      this._raf = requestAnimationFrame(() => {
        this._raf = 0;
        if (this._dirty) this._render();
      });
    }
  }

  _render() {
    this._dirty = false;
    const gl = this._gl;
    if (!gl || !this._prog) return;

    const w = this._canvas.width;
    const h = this._canvas.height;
    if (w < 1 || h < 1) return;

    gl.viewport(0, 0, w, h);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this._gpuMeshes.length) return;

    const aspect = w / h;
    const R = this._radius;
    const near = this._dist > R * 1.25
      ? Math.max(0.05, this._dist - R * 2.2)
      : Math.max(0.02, R * 0.01);
    const far = this._dist + R * 3.0;
    const proj = mat4Perspective(FOV_RAD, aspect, near, far);

    // View matrix: V * p = R(q) * (p - center) + (panX, panY, -dist)
    const rm = quatToMat3Rows(this._quat);
    const cx = this._center[0], cy = this._center[1], cz = this._center[2];
    const tx = -(rm[0] * cx + rm[1] * cy + rm[2] * cz) + this._panX;
    const ty = -(rm[3] * cx + rm[4] * cy + rm[5] * cz) + this._panY;
    const tz = -(rm[6] * cx + rm[7] * cy + rm[8] * cz) - this._dist;
    const view = new Float32Array([
      rm[0], rm[3], rm[6], 0,
      rm[1], rm[4], rm[7], 0,
      rm[2], rm[5], rm[8], 0,
      tx,    ty,    tz,    1,
    ]);

    gl.useProgram(this._prog);
    gl.uniformMatrix4fv(this._u.projection, false, proj);
    gl.uniform2f(this._u.depthRange, Math.max(near, this._dist - R), this._dist + R);

    for (const m of this._gpuMeshes) {
      const mv = mat4Multiply(view, m.worldMat);
      const nm = mat3NormalFromMat4(mv);
      gl.uniformMatrix4fv(this._u.modelView, false, mv);
      gl.uniformMatrix3fv(this._u.normalMatrix, false, nm);
      gl.uniform1f(this._u.hasVertexColor, m.hasVertexColor);
      gl.uniform4fv(this._u.baseColor, m.baseColor);
      gl.uniform1f(this._u.roughness, m.roughness);
      gl.uniform1f(this._u.metallic, m.metallic);

      gl.bindVertexArray(m.vao);
      if (m.idxBuf) {
        gl.drawElements(gl.TRIANGLES, m.indexCount, gl.UNSIGNED_INT, 0);
      } else {
        gl.drawArrays(gl.TRIANGLES, 0, m.vertexCount);
      }
    }
    gl.bindVertexArray(null);
  }
}

if (!customElements.get('pymol-viewer')) {
  customElements.define('pymol-viewer', PymolViewerElement);
}
