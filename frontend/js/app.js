/**
 * ============================================
 * app.js - 前端主控逻辑
 * ============================================
 *
 * 功能:
 *  - 图像上传（文件选择 + 拖拽）
 *  - 调用后端检测 API
 *  - 动态渲染资产盘点报告
 *  - 光晕追踪、十字准星交互
 *  - Toast 消息通知
 */

(function () {
    "use strict";

    // ============================================
    // DOM 元素缓存
    // ============================================
    const $ = (sel) => document.querySelector(sel);
    const $$ = (sel) => document.querySelectorAll(sel);

    const dom = {
        // 上传 & 预览
        uploadZone: $("#upload-zone"),
        fileInput: $("#file-input"),
        imageArea: $("#image-area"),
        imagePreview: $("#image-preview"),
        previewImg: $("#preview-img"),
        glowTracker: $("#glow-tracker"),
        crosshair: $("#crosshair"),

        // 按钮
        btnDetect: $("#btn-detect"),
        btnUpload: $("#btn-upload"),
        btnCamera: $("#btn-camera"),
        btnReset: $("#btn-reset"),

        // 状态
        statusDot: $("#status-dot"),
        statusText: $("#status-text"),
        badgeDetectCount: $("#badge-detect-count"),
        badgeUnplaced: $("#badge-unplaced"),
        inferenceTime: $("#inference-time"),
        timeValue: $("#time-value"),
        footerDevice: $("#footer-device"),

        // 统计
        statTotal: $("#stat-total"),
        statClasses: $("#stat-classes"),
        statRate: $("#stat-rate"),
        statUnplaced: $("#stat-unplaced"),

        // 清单
        inventoryList: $("#inventory-list"),
        warningSection: $("#warning-section"),
        warningList: $("#warning-list"),

        // Toast
        toastContainer: $("#toast-container"),
    };

    // ============================================
    // 状态
    // ============================================
    let currentFile = null;
    let lastReport = null;

    // ============================================
    // 初始化
    // ============================================
    async function init() {
        // 事件绑定
        bindEvents();

        // 后端健康检查
        try {
            const health = await API.healthCheck();
            setStatus(true, "模型就绪");
            dom.footerDevice.textContent = `设备: ${health.model_info?.device || "N/A"}`;
            console.log("✅ 后端连接成功", health);
        } catch (err) {
            setStatus(false, "后端离线");
            console.warn("⚠️ 后端未启动，请运行 python backend/main.py");
            showToast("后端服务未启动，请先启动 API 服务", "error");
        }

        // 检测摄像头支持
        if (navigator.mediaDevices?.getUserMedia) {
            dom.btnCamera.disabled = false;
        }
    }

    function setStatus(online, text) {
        dom.statusText.textContent = text;
        if (online) {
            dom.statusDot.classList.remove("offline");
        } else {
            dom.statusDot.classList.add("offline");
        }
    }

    // ============================================
    // 事件绑定
    // ============================================
    function bindEvents() {
        // 上传按钮
        dom.btnUpload.addEventListener("click", () => dom.fileInput.click());
        dom.fileInput.addEventListener("change", (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });

        // 拖拽上传
        dom.uploadZone.addEventListener("dragover", (e) => {
            e.preventDefault();
            dom.uploadZone.classList.add("drag-over");
        });
        dom.uploadZone.addEventListener("dragleave", () => {
            dom.uploadZone.classList.remove("drag-over");
        });
        dom.uploadZone.addEventListener("drop", (e) => {
            e.preventDefault();
            dom.uploadZone.classList.remove("drag-over");
            const file = e.dataTransfer.files[0];
            if (file && file.type.startsWith("image/")) {
                handleFile(file);
            } else {
                showToast("请上传图像文件", "error");
            }
        });

        // 点击上传区
        dom.uploadZone.addEventListener("click", () => dom.fileInput.click());

        // 检测按钮
        dom.btnDetect.addEventListener("click", runDetection);

        // 重置按钮
        dom.btnReset.addEventListener("click", resetAll);

        // 摄像头（简化版：需要 HTTPS 或 localhost）
        dom.btnCamera.addEventListener("click", openCamera);

        // 鼠标光晕追踪
        dom.imagePreview.addEventListener("mousemove", updateGlowPosition);
        dom.imagePreview.addEventListener("mouseleave", () => {
            dom.glowTracker.style.opacity = "0";
            dom.crosshair.style.opacity = "0";
        });
    }

    // ============================================
    // 文件处理
    // ============================================
    function handleFile(file) {
        if (!file.type.startsWith("image/")) {
            showToast("请上传图像文件", "error");
            return;
        }
        if (file.size > 20 * 1024 * 1024) {
            showToast("文件大小超过 20MB 限制", "error");
            return;
        }

        currentFile = file;
        const url = URL.createObjectURL(file);
        dom.previewImg.src = url;
        dom.uploadZone.style.display = "none";
        dom.imagePreview.style.display = "block";
        dom.btnDetect.disabled = false;
        dom.badgeDetectCount.textContent = "就绪";
        dom.badgeDetectCount.className = "badge";
    }

    // ============================================
    // 执行检测
    // ============================================
    async function runDetection() {
        if (!currentFile) {
            showToast("请先选择图像", "error");
            return;
        }

        dom.btnDetect.disabled = true;
        dom.btnDetect.innerHTML = '<span class="btn-icon">⏳</span> 检测中...';
        dom.badgeDetectCount.textContent = "分析中...";

        try {
            const response = await API.detect(currentFile, true);

            // 更新预览图（带检测框的）
            if (response.image_base64) {
                dom.previewImg.src = `data:image/jpeg;base64,${response.image_base64}`;
            }

            // 渲染报告
            lastReport = response.report;
            renderReport(response.report);

            // 推理耗时
            dom.inferenceTime.style.display = "flex";
            dom.timeValue.textContent = response.process_time_ms;

            // 徽章更新
            const count = response.report.total_devices;
            dom.badgeDetectCount.textContent = `${count} 个设备`;
            dom.badgeDetectCount.className = "badge";

            if (response.report.unplaced_count > 0) {
                dom.badgeUnplaced.style.display = "inline-flex";
                dom.badgeUnplaced.textContent = `⚠️ ${response.report.unplaced_count} 未归位`;
            } else {
                dom.badgeUnplaced.style.display = "none";
            }

            showToast(response.message, "success");

        } catch (err) {
            console.error("检测失败:", err);
            showToast(`检测失败: ${err.message}`, "error");
            dom.badgeDetectCount.textContent = "失败";
            dom.badgeDetectCount.className = "badge";
        } finally {
            dom.btnDetect.disabled = false;
            dom.btnDetect.innerHTML = '<span class="btn-icon">🔍</span> 执行检测';
        }
    }

    // ============================================
    // 渲染报告
    // ============================================
    function renderReport(report) {
        // 统计卡片
        dom.statTotal.textContent = report.total_devices;
        dom.statClasses.textContent = report.unique_classes;
        dom.statRate.textContent = `${(report.compliance_rate * 100).toFixed(0)}%`;
        dom.statUnplaced.textContent = report.unplaced_count;

        // 归位率颜色
        if (report.compliance_rate >= 0.8) {
            dom.statRate.style.color = "var(--neon-green)";
        } else if (report.compliance_rate >= 0.5) {
            dom.statRate.style.color = "var(--warning)";
        } else {
            dom.statRate.style.color = "var(--danger)";
        }

        // 设备清单
        renderInventory(report.by_class, report);

        // 未归位警告
        renderWarnings(report.unplaced);
    }

    /**
     * 渲染设备清单
     */
    function renderInventory(byClass, report) {
        dom.inventoryList.innerHTML = "";

        const entries = Object.entries(byClass);
        if (entries.length === 0) {
            dom.inventoryList.innerHTML = `
                <div class="empty-state">
                    <p>未检测到设备</p>
                    <span>请尝试调整光照或更换角度</span>
                </div>`;
            return;
        }

        // 颜色映射
        const COLORS = [
            "#00ff94", "#ff6b35", "#00e5ff", "#ff0080",
            "#ffd600", "#b347ea", "#00e5ff", "#ff3d00",
            "#64ffda", "#ffab00", "#e040fb", "#448aff",
        ];

        entries.sort((a, b) => b[1] - a[1]); // 按数量降序

        entries.forEach(([name, count], idx) => {
            // 计算该品类的归位率
            const classDets = report.details.filter(d => d.class_name === name);
            const placed = classDets.filter(d => d.status === "已归位").length;
            const classRate = classDets.length > 0 ? (placed / classDets.length * 100).toFixed(0) : "--";

            const item = document.createElement("div");
            item.className = "inventory-item";
            item.innerHTML = `
                <span class="item-icon" style="background:${COLORS[idx % COLORS.length]};box-shadow:0 0 8px ${COLORS[idx % COLORS.length]};"></span>
                <span class="item-name">${name}</span>
                <span class="item-count">×${count}</span>
                <span class="item-rate">归位 ${classRate}%</span>
            `;
            dom.inventoryList.appendChild(item);
        });
    }

    /**
     * 渲染未归位警告列表
     */
    function renderWarnings(unplaced) {
        if (!unplaced || unplaced.length === 0) {
            dom.warningSection.style.display = "none";
            return;
        }

        dom.warningSection.style.display = "block";
        dom.warningList.innerHTML = "";

        unplaced.forEach((d) => {
            const item = document.createElement("div");
            item.className = "warning-item";
            item.innerHTML = `
                <span class="warn-icon">⚠️</span>
                <span>${d.class_name}</span>
                <span style="margin-left:auto;opacity:0.7">置信度 ${(d.confidence * 100).toFixed(0)}%</span>
            `;
            dom.warningList.appendChild(item);
        });
    }

    // ============================================
    // 光晕追踪
    // ============================================
    function updateGlowPosition(e) {
        const rect = dom.imagePreview.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;

        dom.glowTracker.style.left = `${x}px`;
        dom.glowTracker.style.top = `${y}px`;
        dom.glowTracker.style.opacity = "1";

        dom.crosshair.style.left = `${x}px`;
        dom.crosshair.style.top = `${y}px`;
        dom.crosshair.style.opacity = "0.7";
    }

    // ============================================
    // 重置
    // ============================================
    function resetAll() {
        currentFile = null;
        lastReport = null;

        dom.imagePreview.style.display = "none";
        dom.uploadZone.style.display = "flex";
        dom.previewImg.src = "";
        dom.fileInput.value = "";
        dom.btnDetect.disabled = true;
        dom.badgeDetectCount.textContent = "--";
        dom.badgeDetectCount.className = "badge";
        dom.badgeUnplaced.style.display = "none";
        dom.inferenceTime.style.display = "none";

        // 重置统计
        dom.statTotal.textContent = "0";
        dom.statClasses.textContent = "0";
        dom.statRate.textContent = "--";
        dom.statRate.style.color = "var(--neon-cyan)";
        dom.statUnplaced.textContent = "0";

        // 重置清单
        dom.inventoryList.innerHTML = `
            <div class="empty-state">
                <p>等待检测...</p>
                <span>上传桌面照片开始盘点</span>
            </div>`;
        dom.warningSection.style.display = "none";
    }

    // ============================================
    // 摄像头（简化实现）
    // ============================================
    async function openCamera() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "environment" }
            });

            // 创建临时 video 元素捕获帧
            const video = document.createElement("video");
            video.srcObject = stream;
            video.play();

            // 等待摄像头就绪后拍照
            await new Promise((r) => setTimeout(r, 1000));

            const canvas = document.createElement("canvas");
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            canvas.getContext("2d").drawImage(video, 0, 0);

            // 停止摄像头
            stream.getTracks().forEach(t => t.stop());

            // 转为 Blob
            canvas.toBlob((blob) => {
                if (blob) {
                    const file = new File([blob], "camera_capture.jpg", { type: "image/jpeg" });
                    handleFile(file);
                    showToast("摄像头抓拍完成", "success");
                }
            }, "image/jpeg", 0.95);

        } catch (err) {
            showToast(`摄像头访问失败: ${err.message}`, "error");
        }
    }

    // ============================================
    // Toast 消息
    // ============================================
    function showToast(message, type = "info") {
        const toast = document.createElement("div");
        toast.className = `toast ${type}`;
        toast.textContent = message;
        dom.toastContainer.appendChild(toast);

        // 3秒后自动移除
        setTimeout(() => {
            toast.style.opacity = "0";
            toast.style.transform = "translateX(100%)";
            toast.style.transition = "all 0.3s ease-in";
            setTimeout(() => toast.remove(), 300);
        }, 3000);
    }

    // ============================================
    // LAN 手机扫码
    // ============================================
    async function loadLanInfo() {
        try {
            const resp = await fetch(`${API.BASE_URL}/api/v1/lan-info`);
            const data = await resp.json();
            document.getElementById("qr-image").src = data.qr_code_url;
            document.getElementById("qr-image").style.display = "block";
            document.getElementById("qr-spinner").style.display = "none";
            document.getElementById("lan-url").textContent = data.mobile_url;
        } catch (e) {
            document.getElementById("qr-spinner").style.display = "none";
            document.getElementById("lan-url").textContent = "(无法获取 IP，请确保后端已启动)";
        }
    }

    document.getElementById("btn-lan").addEventListener("click", () => {
        document.getElementById("lan-modal").style.display = "flex";
        loadLanInfo();
    });

    document.getElementById("btn-close-lan").addEventListener("click", () => {
        document.getElementById("lan-modal").style.display = "none";
    });

    document.getElementById("lan-modal").addEventListener("click", (e) => {
        if (e.target === e.currentTarget) {
            document.getElementById("lan-modal").style.display = "none";
        }
    });

    // ============================================
    // 启动
    // ============================================
    document.addEventListener("DOMContentLoaded", init);
})();
