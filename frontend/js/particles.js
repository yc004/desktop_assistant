/**
 * ============================================
 * particles.js - 3D 粒子背景系统
 * 基于 Three.js 的科技风格粒子动画
 * ============================================
 *
 * 效果说明:
 *   - 球体分布粒子场，缓慢自转
 *   - 粒子间随机连线（距离阈值内）
 *   - 鼠标交互：吸引/排斥粒子偏移
 *   - 霓虹青色粒子，营造极客氛围
 */

(function () {
    "use strict";

    const canvas = document.getElementById("particle-canvas");
    if (!canvas) return;

    // ============================================
    // Three.js 初始化
    // ============================================
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
    camera.position.z = 30;

    const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

    // ============================================
    // 粒子系统
    // ============================================
    const PARTICLE_COUNT = 600;
    const SPHERE_RADIUS = 18;

    // 粒子几何体
    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(PARTICLE_COUNT * 3);
    const colors = new Float32Array(PARTICLE_COUNT * 3);

    // 存储粒子初始球面坐标（用于旋转）
    const particleBase = new Array(PARTICLE_COUNT);

    for (let i = 0; i < PARTICLE_COUNT; i++) {
        // 球面均匀分布
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        const r = SPHERE_RADIUS * (0.7 + Math.random() * 0.3);

        const x = r * Math.sin(phi) * Math.cos(theta);
        const y = r * Math.sin(phi) * Math.sin(theta);
        const z = r * Math.cos(phi);

        positions[i * 3] = x;
        positions[i * 3 + 1] = y;
        positions[i * 3 + 2] = z;

        particleBase[i] = { x, y, z, r, theta, phi };

        // 霓虹色系：青→紫渐变
        const mix = Math.random();
        colors[i * 3] = 0.0 + mix * 0.7;       // R
        colors[i * 3 + 1] = 0.9 - mix * 0.3;   // G
        colors[i * 3 + 2] = 1.0;                // B
    }

    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    // 圆形粒子纹理（Canvas 生成）
    const spriteCanvas = document.createElement("canvas");
    spriteCanvas.width = 32;
    spriteCanvas.height = 32;
    const ctx = spriteCanvas.getContext("2d");
    const gradient = ctx.createRadialGradient(16, 16, 0, 16, 16, 16);
    gradient.addColorStop(0, "rgba(255, 255, 255, 0.9)");
    gradient.addColorStop(0.3, "rgba(0, 229, 255, 0.6)");
    gradient.addColorStop(1, "rgba(0, 229, 255, 0)");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 32, 32);

    const spriteTexture = new THREE.CanvasTexture(spriteCanvas);

    const material = new THREE.PointsMaterial({
        size: 0.35,
        map: spriteTexture,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        vertexColors: true,
        transparent: true,
        opacity: 0.8,
    });

    const particles = new THREE.Points(geometry, material);
    scene.add(particles);

    // ============================================
    // 连线系统（在粒子之间）
    // ============================================
    const LINE_MAX_DIST = 6;
    const LINE_MAX_COUNT = 150;
    const lineGeometry = new THREE.BufferGeometry();
    const linePositionsArr = new Float32Array(LINE_MAX_COUNT * 6); // 2点 × 3坐标
    lineGeometry.setAttribute("position", new THREE.BufferAttribute(linePositionsArr, 3));
    lineGeometry.setDrawRange(0, 0);

    const lineMaterial = new THREE.LineBasicMaterial({
        color: 0x00e5ff,
        transparent: true,
        opacity: 0.08,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
    });

    const lines = new THREE.LineSegments(lineGeometry, lineMaterial);
    scene.add(lines);

    // ============================================
    // 鼠标交互
    // ============================================
    const mouse = { x: 0, y: 0, tx: 0, ty: 0 };

    document.addEventListener("mousemove", (e) => {
        mouse.tx = (e.clientX / window.innerWidth) * 2 - 1;
        mouse.ty = -(e.clientY / window.innerHeight) * 2 + 1;
    });

    // 移动端触摸
    document.addEventListener("touchmove", (e) => {
        mouse.tx = (e.touches[0].clientX / window.innerWidth) * 2 - 1;
        mouse.ty = -(e.touches[0].clientY / window.innerHeight) * 2 + 1;
    }, { passive: true });

    // ============================================
    // 动画循环
    // ============================================
    let time = 0;

    function animate() {
        requestAnimationFrame(animate);
        time += 0.002;

        // 鼠标平滑跟随
        mouse.x += (mouse.tx - mouse.x) * 0.05;
        mouse.y += (mouse.ty - mouse.y) * 0.05;

        // 旋转粒子场
        particles.rotation.y += 0.0015;
        particles.rotation.x += mouse.y * 0.0005;
        particles.rotation.z += 0.0003;

        // 更新粒子位置（鼠标扰动）
        const posArr = geometry.attributes.position.array;
        for (let i = 0; i < PARTICLE_COUNT; i++) {
            const base = particleBase[i];
            const perturbX = mouse.x * 2 * Math.sin(time * 3 + i * 0.1);
            const perturbY = mouse.y * 2 * Math.cos(time * 2 + i * 0.1);
            posArr[i * 3] = base.x + perturbX;
            posArr[i * 3 + 1] = base.y + perturbY;
            posArr[i * 3 + 2] = base.z;
        }
        geometry.attributes.position.needsUpdate = true;

        // 更新连线（随机采样，性能优化）
        const p = geometry.attributes.position.array;
        let lineIdx = 0;
        let lineCount = 0;

        const sampleStep = Math.max(1, Math.floor(PARTICLE_COUNT / 100));
        for (let i = 0; i < PARTICLE_COUNT && lineCount < LINE_MAX_COUNT; i += sampleStep) {
            for (let j = i + 1; j < PARTICLE_COUNT && lineCount < LINE_MAX_COUNT; j += sampleStep) {
                const dx = p[i * 3] - p[j * 3];
                const dy = p[i * 3 + 1] - p[j * 3 + 1];
                const dz = p[i * 3 + 2] - p[j * 3 + 2];
                const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);

                if (dist < LINE_MAX_DIST) {
                    linePositionsArr[lineIdx] = p[i * 3];
                    linePositionsArr[lineIdx + 1] = p[i * 3 + 1];
                    linePositionsArr[lineIdx + 2] = p[i * 3 + 2];
                    linePositionsArr[lineIdx + 3] = p[j * 3];
                    linePositionsArr[lineIdx + 4] = p[j * 3 + 1];
                    linePositionsArr[lineIdx + 5] = p[j * 3 + 2];
                    lineIdx += 6;
                    lineCount++;
                }
            }
        }

        lineGeometry.setDrawRange(0, lineCount * 2);
        lineGeometry.attributes.position.needsUpdate = true;

        // 动态透明度（在 0.06~0.12 之间波动）
        lineMaterial.opacity = 0.06 + Math.sin(time * 0.5) * 0.03;

        renderer.render(scene, camera);
    }

    // ============================================
    // 窗口缩放
    // ============================================
    window.addEventListener("resize", () => {
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });

    // 启动动画循环
    animate();
})();
