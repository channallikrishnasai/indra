// WebGL2 backend for the INDRA convolutions (3x3 with replicate padding, and 1x1). Float32 throughout.
// Layout: a feature map [C,H,W] is packed into an RGBA32F texture of size (W*G) x H, where G = ceil(C/4) and
// texel (g*W + x, y) holds channels g*4..g*4+3 at pixel (y, x). Weights are packed into a texture of size
// (Go*Gi*taps + Go) x 4: texel (col, j) holds, for output lane j of output group go, the 4 input-channel weights.
// Only the convolutions run on the GPU; GroupNorm, GELU and the residual adds stay on the CPU (see indra.js).

const VS = `#version 300 es
in vec2 aPos; void main(){ gl_Position = vec4(aPos, 0.0, 1.0); }`;

const FS = `#version 300 es
precision highp float;
uniform sampler2D uIn; uniform sampler2D uW;
uniform int uW_; uniform int uH; uniform int uGi; uniform int uK; uniform int uTaps; uniform int uBiasCol;
out vec4 fragColor;
void main(){
  ivec2 fc = ivec2(gl_FragCoord.xy);
  int go = fc.x / uW_; int x = fc.x - go * uW_; int y = fc.y;
  int off = (uK == 3) ? 1 : 0;
  vec4 acc = texelFetch(uW, ivec2(uBiasCol + go, 0), 0);
  for (int g = 0; g < uGi; g++) {
    for (int t = 0; t < uTaps; t++) {
      int ky = (uK == 3) ? t / 3 : 0; int kx = (uK == 3) ? t - (t / 3) * 3 : 0;
      int ix = clamp(x + kx - off, 0, uW_ - 1); int iy = clamp(y + ky - off, 0, uH - 1);
      vec4 v = texelFetch(uIn, ivec2(g * uW_ + ix, iy), 0);
      int col = (go * uGi + g) * uTaps + t;
      mat4 M = transpose(mat4(texelFetch(uW, ivec2(col, 0), 0), texelFetch(uW, ivec2(col, 1), 0),
                              texelFetch(uW, ivec2(col, 2), 0), texelFetch(uW, ivec2(col, 3), 0)));
      acc += M * v;
    }
  }
  fragColor = acc;
}`;

export class GPUConv {
  constructor(canvas, W, H) {
    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error('WebGL2 not available');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('float render targets not available');
    this.gl = gl; this.W = W; this.H = H;
    const vs = this.sh(gl.VERTEX_SHADER, VS), fs = this.sh(gl.FRAGMENT_SHADER, FS);
    const p = gl.createProgram(); gl.attachShader(p, vs); gl.attachShader(p, fs); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    this.prog = p;
    this.u = {}; for (const n of ['uIn', 'uW', 'uW_', 'uH', 'uGi', 'uK', 'uTaps', 'uBiasCol']) this.u[n] = gl.getUniformLocation(p, n);
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(p, 'aPos'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.fb = gl.createFramebuffer();
    this.layers = new Map();
  }
  sh(type, src) {
    const gl = this.gl, s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  tex(w, h, data) {
    const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data);
    return t;
  }
  // pack weights once per layer. w [Cout,Cin,K,K], b [Cout]. Cached by the weight array identity.
  layer(w, b, Cin, Cout, K) {
    if (this.layers.has(w)) return this.layers.get(w);
    const taps = K * K, Gi = Math.ceil(Cin / 4), Go = Math.ceil(Cout / 4);
    const cols = Go * Gi * taps + Go, data = new Float32Array(4 * cols * 4);
    const put = (col, j, l, v) => { data[((j * cols) + col) * 4 + l] = v; };
    for (let go = 0; go < Go; go++) for (let g = 0; g < Gi; g++) for (let t = 0; t < taps; t++) {
      const col = (go * Gi + g) * taps + t;
      for (let j = 0; j < 4; j++) for (let l = 0; l < 4; l++) {
        const oc = go * 4 + j, ic = g * 4 + l;
        if (oc < Cout && ic < Cin) put(col, j, l, w[((oc * Cin + ic) * K * K) + t]);
      }
    }
    const biasCol = Go * Gi * taps;
    for (let go = 0; go < Go; go++) for (let l = 0; l < 4; l++) { const oc = go * 4 + l; if (oc < Cout) put(biasCol + go, 0, l, b[oc]); }
    const gl = this.gl, tex = this.tex(cols, 4, data);
    const L = { tex, Cin, Cout, K, taps, Gi, Go, biasCol };
    this.layers.set(w, L);
    return L;
  }
  // inp: channel-major CPU array [Cin*H*W]; returns channel-major [Cout*H*W]
  run(L, inp) {
    const gl = this.gl, W = this.W, H = this.H, Gi = L.Gi, Go = L.Go;
    const inW = W * Gi, pix = new Float32Array(H * inW * 4);
    for (let c = 0; c < L.Cin; c++) {
      const g = c >> 2, lane = c & 3;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) pix[((y * inW) + g * W + x) * 4 + lane] = inp[c * H * W + y * W + x];
    }
    const inTex = this.tex(inW, H, pix);
    const outW = W * Go;
    const outTex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, outTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, outW, H, 0, gl.RGBA, gl.FLOAT, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outTex, 0);
    gl.viewport(0, 0, outW, H);
    gl.useProgram(this.prog);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, inTex); gl.uniform1i(this.u.uIn, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, L.tex); gl.uniform1i(this.u.uW, 1);
    gl.uniform1i(this.u.uW_, W); gl.uniform1i(this.u.uH, H); gl.uniform1i(this.u.uGi, Gi);
    gl.uniform1i(this.u.uK, L.K); gl.uniform1i(this.u.uTaps, L.taps); gl.uniform1i(this.u.uBiasCol, L.biasCol);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const rd = new Float32Array(outW * H * 4);
    gl.readPixels(0, 0, outW, H, gl.RGBA, gl.FLOAT, rd);
    gl.deleteTexture(inTex); gl.deleteTexture(outTex);
    const out = new Float32Array(L.Cout * H * W);
    for (let oc = 0; oc < L.Cout; oc++) {
      const go = oc >> 2, lane = oc & 3;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out[oc * H * W + y * W + x] = rd[((y * outW) + go * W + x) * 4 + lane];
    }
    return out;
  }
}
