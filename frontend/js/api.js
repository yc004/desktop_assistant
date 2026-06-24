/**
 * ============================================
 * api.js - 后端 API 通信层
 * ============================================
 *
 * 封装所有与 FastAPI 后端的 HTTP 通信。
 * 支持两种图像上传方式：JSON Base64 / FormData
 */

const API = (function () {
    "use strict";

    // 自动检测后端地址：开发时 localhost，生产同源
    const BASE_URL = (() => {
        const host = window.location.hostname;
        const port = window.location.port;
        // 如果页面是由 FastAPI 静态文件服务提供的，则同源
        // 否则默认指向 localhost:8765
        if (port === "8765" || port === "8000") {
            return `http://${host}:${port}`;
        }
        return "http://localhost:8765";
    })();

    const API_PREFIX = "/api/v1";

    /**
     * 通用 fetch 封装（含超时）
     */
    async function request(url, options = {}, timeoutMs = 30000) {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), timeoutMs);

        let response;
        try {
            response = await fetch(url, {
                ...options,
                signal: controller.signal,
            });
        } catch (err) {
            clearTimeout(timer);
            if (err.name === "AbortError") {
                throw new Error("请求超时，请检查网络或缩小图片");
            }
            throw new Error(`无法连接服务器 (${BASE_URL})，请确认后端已启动`);
        }
        clearTimeout(timer);

        if (!response.ok) {
            // 尝试解析错误体（可能是 JSON 或 HTML）
            let detail = `HTTP ${response.status}`;
            try {
                const errorBody = await response.json();
                detail = errorBody.detail || errorBody.message || detail;
            } catch {
                const text = await response.text().catch(() => "");
                if (text.includes("<!DOCTYPE") || text.includes("<html")) {
                    detail = `服务器返回错误页 (${response.status})，请检查 API 路径`;
                } else {
                    detail = text.slice(0, 200) || detail;
                }
            }
            throw new Error(detail);
        }

        return await response.json();
    }

    // ============================================
    // 公开 API
    // ============================================

    return {
        BASE_URL,

        /**
         * 健康检查
         */
        async healthCheck() {
            return request(`${BASE_URL}${API_PREFIX}/health`);
        },

        /**
         * 获取模型信息
         */
        async getModelInfo() {
            return request(`${BASE_URL}${API_PREFIX}/model/info`);
        },

        /**
         * 通过 JSON Base64 上传图像并检测
         * @param {File|Blob} file - 图像文件
         * @param {boolean} drawBoxes - 是否绘制检测框
         */
        async detectByBase64(file, drawBoxes = true) {
            return new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = async () => {
                    try {
                        const base64 = reader.result; // data:image/...;base64,...
                        const result = await request(
                            `${BASE_URL}${API_PREFIX}/detect`,
                            {
                                method: "POST",
                                headers: { "Content-Type": "application/json" },
                                body: JSON.stringify({
                                    image: base64,
                                    draw_boxes: drawBoxes,
                                }),
                            },
                            60000
                        );
                        resolve(result);
                    } catch (err) {
                        reject(err);
                    }
                };
                reader.onerror = () => reject(new Error("文件读取失败"));
                reader.readAsDataURL(file);
            });
        },

        /**
         * 通过 FormData 上传图像并检测
         * @param {File|Blob} file - 图像文件
         * @param {boolean} drawBoxes - 是否绘制检测框
         */
        async detectByUpload(file, drawBoxes = true) {
            const formData = new FormData();
            formData.append("file", file);
            // draw_boxes 作为 query param
            const url = `${BASE_URL}${API_PREFIX}/detect/upload?draw_boxes=${drawBoxes}`;

            return request(
                url,
                {
                    method: "POST",
                    body: formData,
                    // 不设置 Content-Type，让浏览器自动处理 multipart 边界
                },
                60000
            );
        },

        /**
         * 检测图像（自动选择上传方式）
         * 优先使用 FormData（效率更高），降级为 Base64
         */
        async detect(file, drawBoxes = true) {
            // FormData 方式更高效（无需 Base64 编码膨胀）
            try {
                return await this.detectByUpload(file, drawBoxes);
            } catch (err) {
                console.warn("FormData 上传失败，尝试 Base64:", err.message);
                return this.detectByBase64(file, drawBoxes);
            }
        },
    };
})();
