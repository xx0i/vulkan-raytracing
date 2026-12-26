#include "application.h"
#include <filesystem>
#include <glm/gtc/packing.hpp>
#include <cstdio>
#include <cmath>
#include <initializer_list>
#include <fstream>
#include <map>
#include <array>

namespace 
{
	constexpr bool EVAL_RUN_STATIC = true; 
	constexpr bool EVAL_RUN_MOTION = true; 
	constexpr bool EVAL_RUN_AREA = false;
	constexpr bool EVAL_RUN_MINI = false; // references + raw + temporal only
	constexpr bool MOTION_REPEAT_TEST = false;
	constexpr bool EVAL_RUN_STEP = false;
	constexpr bool EVAL_RUN_CAP = false;
	constexpr bool EVAL_RUN_CAP_MOTION = true;
	constexpr bool EVAL_RUN_ML = false;

	constexpr uint32_t ORIG_FLAGS = EVAL_LINEAR_OUTPUT | EVAL_LEGACY_REPROJECTION | EVAL_LEGACY_VELOCITY |
		EVAL_NEIGHBOR_CLAMP | EVAL_NO_CLASS_TEST | EVAL_NO_MOTION_ALPHA |
		EVAL_FIXED_VARIANCE_FLOOR | EVAL_NO_VAR_PROPAGATION | EVAL_NO_VAR_SCALING;
	constexpr uint32_t REF_FRAMES_STATIC = 4096;    // per half: 4096 for the final run
	constexpr uint32_t REF_FRAMES_MOTION = 1024;     // per pose: 1024 for the final run

	constexpr int EVAL_POSE = 0;
	constexpr const char* EVAL_TAG = "eval-final-v3";   // free text: change it when something the folder doesn't capture changes

	uint32_t lightScaleBits(float s) { return uint32_t(std::lround(s * 32.0f)) << EVAL_LIGHT_SCALE_SHIFT; }
	uint32_t capBits(uint32_t c) { return c << EVAL_HISTORY_CAP_SHIFT; }

	constexpr uint32_t OLD_FILTER = EVAL_NO_VAR_PROPAGATION | EVAL_NO_VAR_SCALING;
}

void application::runEvaluation()
{
	applyEvalPose();
	updateCameraVectors();

	evalMode = true;   // freezes input in drawFrameRayTracing

	// refuse to run at the wrong resolution
	if (swapChainExtent.width != 1280 || swapChainExtent.height != 720)
		throw std::runtime_error("eval requires a 1280x720 swapchain");

	std::filesystem::create_directories("eval");

	{
		char cam[160];
		std::snprintf(cam, sizeof(cam), " cam=(%.3f,%.3f,%.3f,%.2f,%.2f)",
			camera.position.x, camera.position.y, camera.position.z,
			glm::degrees(camera.yaw), glm::degrees(camera.pitch));
		const std::string stamp = std::string("pose=") + std::to_string(EVAL_POSE) + cam +
			" refStatic=" + std::to_string(REF_FRAMES_STATIC) + " refMotion=" + std::to_string(REF_FRAMES_MOTION) +
			" tag=" + EVAL_TAG;
		const std::string path = "eval/stamp.txt";
		if (std::filesystem::exists(path))
		{
			std::ifstream in(path); std::string old; std::getline(in, old);
			if (old != stamp)
				throw std::runtime_error("eval/ was made with [" + old + "] but this run is [" + stamp + "]. Rename or delete it.");
		}
		else
		{
			std::ofstream(path) << stamp << "\n";
		}
	}

	if (!std::filesystem::exists("eval/ref_a.bin"))
	{
		captureReference(REF_FRAMES_STATIC, EVAL_LINEAR_OUTPUT | EVAL_ALL_LIGHTS, 1000000, "eval/ref_a.bin");
		captureReference(REF_FRAMES_STATIC, EVAL_LINEAR_OUTPUT | EVAL_ALL_LIGHTS, 3000000, "eval/ref_b.bin");
	}

	if (EVAL_RUN_STATIC)
	{
		applyEvalPose();
		const std::vector<uint32_t> cp = { 1, 2, 4, 8, 16, 32, 64, 128 };
		const uint32_t L = EVAL_LINEAR_OUTPUT;

		captureTrial("raw", 0, L, cp, true);
		captureTrial("temporal", 0, L, cp, false);
		captureTrial("full", 5, L, cp, false);
		captureTrial("temporal_clamp", 0, L | EVAL_NEIGHBOR_CLAMP, cp, false);
		captureTrial("full_clamp", 5, L | EVAL_NEIGHBOR_CLAMP, cp, false);
		captureTrial("full_noclass", 5, L | EVAL_NO_CLASS_TEST, cp, false);
		captureTrial("full_fixedfloor", 5, L | EVAL_FIXED_VARIANCE_FLOOR, cp, false);
		captureTrial("full_legacyvel", 5, L | EVAL_LEGACY_VELOCITY, cp, false);
		captureTrial("full_legacyrepro", 5, L | EVAL_LEGACY_REPROJECTION, cp, false);

		captureTrial("orig", 5, ORIG_FLAGS, cp, false);
		captureTrial("temporal_orig", 0, ORIG_FLAGS, cp, false);
		captureTrial("orig_legacylen", 5, ORIG_FLAGS | EVAL_LEGACY_HISTORY_LEN, cp, false);

		captureTrial("area_raw", 0, L | EVAL_AREA_SAMPLING, cp, true);
		captureTrial("area_full", 5, L | EVAL_AREA_SAMPLING, cp, false);
		if (!std::filesystem::exists("eval/ref_area.bin"))
			captureReference(REF_FRAMES_STATIC * 2, L | EVAL_AREA_SAMPLING, 7000000, "eval/ref_area.bin");

		captureTrial("full_old", 5, L | OLD_FILTER, cp, false);
	}

	if (EVAL_RUN_MOTION || EVAL_RUN_CAP_MOTION)
	{
		runMotionEvaluation();
		applyEvalPose();
	}

	if (EVAL_POSE == 0 && (EVAL_RUN_STEP || EVAL_RUN_CAP))
	{
		runStepEvaluation();
	}

	if (EVAL_RUN_CAP)
	{
		applyEvalPose();
		const std::vector<uint32_t> cp = { 1, 2, 4, 8, 16, 32, 64, 128 };
		const uint32_t L = EVAL_LINEAR_OUTPUT;
		if (!std::filesystem::exists("eval/full_f128.bin"))
			captureTrial("full", 5, L, cp, false);
		for (uint32_t c : { 16u, 32u, 64u })
			captureTrial("full_cap" + std::to_string(c), 5, L | capBits(c), cp, false);

		for (uint32_t c : { 16u, 32u })
			captureTrial("full_capS" + std::to_string(c), 5, L | capBits(c) | EVAL_CAP_SCALED_FLOOR, cp, false);
	}

	if (EVAL_RUN_ML)
	{
		applyEvalPose();
		const std::vector<uint32_t> cp = { 1, 2, 4, 8, 16, 32, 64, 128 };
		const uint32_t L = EVAL_LINEAR_OUTPUT;
		captureTrial("raw", 0, L, cp, true);
		captureTrial("temporal", 0, L, cp, false);
		captureTrial("full", 5, L, cp, false);
		captureTrial("full_clamp", 5, L | EVAL_NEIGHBOR_CLAMP, cp, false);
		captureTrial("full_capS16", 5, L | capBits(16) | EVAL_CAP_SCALED_FLOOR, cp, false);
		captureTrial("raw_all", 0, L | EVAL_ALL_LIGHTS, cp, true);
		captureTrial("temporal_all", 0, L | EVAL_ALL_LIGHTS, cp, false);
		captureTrial("full_all", 5, L | EVAL_ALL_LIGHTS, cp, false);
	}

	if (EVAL_RUN_AREA)
	{
		applyEvalPose();
		const std::vector<uint32_t> cp = { 1, 2, 4, 8, 16, 32, 64, 128 };
		const uint32_t L = EVAL_LINEAR_OUTPUT;

		if (!EVAL_RUN_STATIC)
		{
			captureTrial("raw", 0, L, cp, true);
			captureTrial("temporal", 0, L, cp, false);
			captureTrial("full", 5, L, cp, false);
			captureTrial("full_old", 5, L | OLD_FILTER, cp, false);
		}

		captureTrial("area_raw", 0, L | EVAL_AREA_SAMPLING, cp, true);
		captureTrial("area_full", 5, L | EVAL_AREA_SAMPLING, cp, false);
		if (!std::filesystem::exists("eval/ref_area.bin"))
			captureReference(REF_FRAMES_STATIC * 2, L | EVAL_AREA_SAMPLING, 7000000, "eval/ref_area.bin");
	}

	if (EVAL_RUN_MINI)
	{
		const std::vector<uint32_t> cp = { 1, 2, 4, 8, 16, 32, 64, 128 };
		if (!std::filesystem::exists("eval/ref_a.bin"))
		{
			captureReference(REF_FRAMES_STATIC, EVAL_LINEAR_OUTPUT, 1000000, "eval/ref_a.bin");
			captureReference(REF_FRAMES_STATIC, EVAL_LINEAR_OUTPUT, 3000000, "eval/ref_b.bin");
		}
		captureTrial("raw", 0, EVAL_LINEAR_OUTPUT, cp, true);
		captureTrial("temporal", 0, EVAL_LINEAR_OUTPUT, cp, false);
		evalMode = false;
		return;
	}

	evalMode = false;
	std::printf("eval run finished!!");
}

void application::captureReference(uint32_t frames, uint32_t flags, uint32_t seedStart, const std::string& outPath)
{
	evalFlags = flags; evalLastPass = 0;
	resetHistory();
	frameCounter = seedStart; totalFrameCount = 0;

	std::vector<double> sum;
	for (uint32_t f = 0; f < frames; ++f)
	{
		glfwPollEvents();
		drawFrameRayTracing();
		vkDeviceWaitIdle(device);
		auto px = readbackRGBA16F(storeImage);
		if (sum.empty()) sum.assign(px.size(), 0.0);
		for (size_t i = 0; i < px.size(); ++i) sum[i] += px[i];
		if (f == 0 || (f + 1) % 32 == 0 || f + 1 == frames)
		{
			std::printf("ref (%s): frame %u / %u\n", outPath.c_str(), f + 1, frames);
			std::fflush(stdout);
		}
	}

	std::vector<float> mean(sum.size());
	for (size_t i = 0; i < sum.size(); ++i) mean[i] = float(sum[i] / frames);
	writeRaw(outPath, mean);
}

void application::captureTrial(const std::string& tag, int lastPass, uint32_t flags,
	const std::vector<uint32_t>& checkpoints, bool raw)
{
	evalLastPass = lastPass; evalFlags = flags;
	resetHistory();
	frameCounter = 0; totalFrameCount = 0;   // identical sample stream for every trial

	size_t next = 0;
	for (uint32_t f = 1; f <= checkpoints.back(); ++f)
	{
		glfwPollEvents();
		drawFrameRayTracing();
		vkDeviceWaitIdle(device);

		if (f == checkpoints[next])
		{
			VkImage img = raw ? storeImage : (lastPass % 2 == 0 ? computeImageA : computeImageB);
			writeRaw("eval/" + tag + "_f" + std::to_string(f) + ".bin", readbackRGBA16F(img));
			std::printf("%s: wrote frame %u\n", tag.c_str(), f);

			if (!raw && lastPass == 5)   // history length for the Catmull-Rom ablation
			{
				VkImage hist = (f % 2 == 1) ? accumulationImageA : accumulationImageB;
				writeRaw("eval/" + tag + "_hist_f" + std::to_string(f) + ".bin", readbackRGBA32F(hist));
				std::printf("%s: wrote frame %u\n", tag.c_str(), f);
			}
			++next;
		}
	}
}

void application::resetHistory()
{
	vkDeviceWaitIdle(device);
	VkClearColorValue zero = {};
	VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	VkCommandBuffer cmd = beginSingleTimeCommands();
	for (VkImage img : { accumulationImageA, accumulationImageB, momentImageA, momentImageB })
		vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
	endSingleTimeCommands(cmd);
}

std::vector<float> application::readbackRGBA16F(VkImage image)
{
	const uint32_t w = swapChainExtent.width, h = swapChainExtent.height;
	VkDeviceSize size = VkDeviceSize(w) * h * 4 * sizeof(uint16_t);

	VkBuffer staging; VkDeviceMemory stagingMem;
	createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, staging, stagingMem);

	VkCommandBuffer cmd = beginSingleTimeCommands();
	VkBufferImageCopy region{};
	region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.imageExtent = { w, h, 1 };
	vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, staging, 1, &region);
	endSingleTimeCommands(cmd);

	void* mapped; vkMapMemory(device, stagingMem, 0, size, 0, &mapped);
	const uint16_t* src = static_cast<const uint16_t*>(mapped);
	std::vector<float> out(size_t(w) * h * 4);
	for (size_t i = 0; i < out.size(); ++i) out[i] = glm::unpackHalf1x16(src[i]);
	vkUnmapMemory(device, stagingMem);
	vkDestroyBuffer(device, staging, nullptr);
	vkFreeMemory(device, stagingMem, nullptr);
	return out;
}

std::vector<float> application::readbackRGBA32F(VkImage image)
{
	const uint32_t w = swapChainExtent.width, h = swapChainExtent.height;
	VkDeviceSize size = VkDeviceSize(w) * h * 4 * sizeof(float);

	VkBuffer staging; VkDeviceMemory stagingMem;
	createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, staging, stagingMem);

	VkCommandBuffer cmd = beginSingleTimeCommands();
	VkBufferImageCopy region{};
	region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.imageExtent = { w, h, 1 };
	vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, staging, 1, &region);
	endSingleTimeCommands(cmd);

	void* mapped; vkMapMemory(device, stagingMem, 0, size, 0, &mapped);
	std::vector<float> out(size_t(w) * h * 4);
	memcpy(out.data(), mapped, size);
	vkUnmapMemory(device, stagingMem);
	vkDestroyBuffer(device, staging, nullptr);
	vkFreeMemory(device, stagingMem, nullptr);
	return out;
}

void application::writeRaw(const std::string& path, const std::vector<float>& px)
{
	uint32_t dims[2] = { swapChainExtent.width, swapChainExtent.height };
	std::ofstream f(path, std::ios::binary);
	f.write(reinterpret_cast<const char*>(dims), sizeof(dims));
	f.write(reinterpret_cast<const char*>(px.data()), px.size() * sizeof(float));
}

void application::setPoseOnPath(float t)
{
	const glm::vec3 basePos(2.26706f, 1.03305f, 1.17492f);
	const float baseYaw = glm::radians(-135.222);
	const float basePitch = glm::radians(-4.826);

	glm::vec3 front(cos(basePitch) * cos(baseYaw), cos(basePitch) * sin(baseYaw), sin(basePitch));
	glm::vec3 right = glm::normalize(glm::cross(front, glm::vec3(0.0f, 0.0f, 1.0f)));
	glm::vec3 up = glm::normalize(glm::cross(right, front));

	camera.position = basePos + t * (0.15f * right + 0.15f * up + 0.15f * front);
	camera.yaw = baseYaw + t * glm::radians(3.0f);
	camera.pitch = basePitch + t * glm::radians(2.0f);
	updateCameraVectors();
}

void application::captureMotionReferences(const std::vector<float>& ts, uint32_t frames)
{
	for (size_t j = 0; j < ts.size(); ++j)
	{
		setPoseOnPath(ts[j]);
		captureReference(frames, EVAL_LINEAR_OUTPUT, 5000000u + uint32_t(j) * 100000u,
			"eval/mref_t" + std::to_string(j) + ".bin");
	}
}

void application::captureSpatialOnly(const std::vector<float>& ts, uint32_t flags, const std::string& tag) // no history
{
	evalLastPass = 5; evalFlags = flags;
	for (size_t j = 0; j < ts.size(); ++j)
	{
		setPoseOnPath(ts[j]);
		historyInitialized = false;
		resetHistory();
		frameCounter = 0; totalFrameCount = 0;
		drawFrameRayTracing();
		vkDeviceWaitIdle(device);
		writeRaw("eval/m_" + tag + "_t" + std::to_string(j) + ".bin", readbackRGBA16F(computeImageB));
	}
}

void application::captureMotionTrial(const std::string& tag, int lastPass, uint32_t flags, uint32_t warmup,
	uint32_t motionFrames, const std::vector<float>& ts, const std::string& prefix)
{
	evalLastPass = lastPass; evalFlags = flags;
	setPoseOnPath(0.0f);
	historyInitialized = false; // first frame: previous matrices equal current
	resetHistory();
	frameCounter = 0; totalFrameCount = 0;

	size_t next = 0;
	const uint32_t total = warmup + motionFrames;
	for (uint32_t f = 1; f <= total && next < ts.size(); ++f)
	{
		float t = (f <= warmup) ? 0.0f : float(f - warmup) / float(motionFrames);
		setPoseOnPath(t);
		glfwPollEvents();
		drawFrameRayTracing();
		vkDeviceWaitIdle(device);

		if (f == warmup + uint32_t(std::lround(ts[next] * motionFrames)))
		{
			VkImage img = (lastPass % 2 == 0) ? computeImageA : computeImageB;
			writeRaw(prefix + "_" + tag + "_t" + std::to_string(next) + ".bin", readbackRGBA16F(img));
			VkImage hist = (f % 2 == 1) ? accumulationImageA : accumulationImageB;
			writeRaw(prefix + "_" + tag + "_hist_t" + std::to_string(next) + ".bin", readbackRGBA32F(hist));
			++next;
		}
	}
}

void application::runMotionEvaluation()
{
	if (MOTION_REPEAT_TEST)
	{
		using Hashes = std::array<uint64_t, 5>;
		const char* names[5] = { "radiance", "normal/depth", "albedo", "velocity", "history" };
		std::vector<Hashes> baseline;
		int diverged = 0;

		for (int r = 0; r < 100; ++r)
		{
			for (int k = 0; k < r % 3; ++k) { drawFrameRayTracing(); vkDeviceWaitIdle(device); }
			evalLastPass = 5; evalFlags = EVAL_LINEAR_OUTPUT | EVAL_NO_MOTION_ALPHA;
			setPoseOnPath(0.0f);
			historyInitialized = false;
			resetHistory();
			frameCounter = 0; totalFrameCount = 0;

			std::vector<Hashes> cur;
			bool reported = false;
			for (uint32_t f = 1; f <= 176; ++f)
			{
				float t = (f <= 128) ? 0.0f : float(f - 128) / 48.0f;
				setPoseOnPath(t);
				glfwPollEvents();
				drawFrameRayTracing();
				vkDeviceWaitIdle(device);
				if (frameCounter != f)
					std::printf("r=%d f=%u: frame counter is %u (swapchain event or skipped frame)\n", r, f, frameCounter);

				VkImage hist = (f % 2 == 1) ? accumulationImageA : accumulationImageB;
				Hashes h = { hashImageBytes(storeImage, 8), hashImageBytes(normalImage, 8), hashImageBytes(albedoImage, 4),
							 hashImageBytes(velocityImage, 4), hashImageBytes(hist, 16) };
				cur.push_back(h);

				if (r > 0 && !reported && h != baseline[f - 1])
				{
					std::printf("r=%d (slot-shift %d) diverges at frame %u; differing:", r, r % 3, f);
					for (int i = 0; i < 5; ++i) if (h[i] != baseline[f - 1][i]) std::printf(" %s", names[i]);
					std::printf("\n");
					reported = true; ++diverged;
				}
			}
			if (r == 0) baseline = cur;
			if (diverged >= 3) break;
		}
		std::printf("done: %d repeats diverged from repeat 0\n", diverged);
		return;
	}

	const std::vector<float> ts = { 1.f / 6, 2.f / 6, 3.f / 6, 4.f / 6, 5.f / 6, 1.0f };
	const uint32_t warmup = 128;
	const uint32_t L = EVAL_LINEAR_OUTPUT;

	if (!std::filesystem::exists("eval/mref_t0.bin"))
		captureMotionReferences(ts, REF_FRAMES_MOTION);

	if (EVAL_RUN_MOTION)
	{
		captureSpatialOnly(ts, L, "nohistory");
		captureSpatialOnly(ts, L, "nohistory");
		captureSpatialOnly(ts, L | OLD_FILTER, "nohistory_old");
	}

	struct speedCfg { const char* name; uint32_t frames; };
	for (const speedCfg& s : std::initializer_list<speedCfg>{ { "slow", 192 }, { "fast", 48 } })
	{
		const std::string p = std::string("eval/m_") + s.name;

		if (EVAL_RUN_MOTION)
		{
			captureMotionTrial("default", 5, L, warmup, s.frames, ts, p);
			captureMotionTrial("clamp", 5, L | EVAL_NEIGHBOR_CLAMP, warmup, s.frames, ts, p);
			captureMotionTrial("noalpha", 5, L | EVAL_NO_MOTION_ALPHA, warmup, s.frames, ts, p);
			captureMotionTrial("fixedfloor", 5, L | EVAL_FIXED_VARIANCE_FLOOR, warmup, s.frames, ts, p);
			captureMotionTrial("noclass", 5, L | EVAL_NO_CLASS_TEST, warmup, s.frames, ts, p);
			captureMotionTrial("legacyrepro", 5, L | EVAL_LEGACY_REPROJECTION, warmup, s.frames, ts, p);
			captureMotionTrial("legacyvel", 5, L | EVAL_LEGACY_VELOCITY, warmup, s.frames, ts, p);

			captureMotionTrial("orig", 5, ORIG_FLAGS, warmup, s.frames, ts, p);
			captureMotionTrial("legacyrepro_clamp", 5, L | EVAL_LEGACY_REPROJECTION | EVAL_NEIGHBOR_CLAMP, warmup, s.frames, ts, p);
			captureMotionTrial("oldfilter", 5, L | OLD_FILTER, warmup, s.frames, ts, p);
			captureMotionTrial("tclass", 5, L | EVAL_TEMPORAL_CLASS_TEST, warmup, s.frames, ts, p);
		}

		if (EVAL_RUN_CAP_MOTION)
		{
			for (uint32_t c : { 16u, 32u, 64u })
				captureMotionTrial("cap" + std::to_string(c), 5, L | capBits(c), warmup, s.frames, ts, p);
			for (uint32_t c : { 16u, 32u })
				captureMotionTrial("capS" + std::to_string(c), 5, L | capBits(c) | EVAL_CAP_SCALED_FLOOR, warmup, s.frames, ts, p);
		}
	}
}

uint64_t application::hashImageBytes(VkImage image, uint32_t bytesPerPixel)
{
	const uint32_t w = swapChainExtent.width, h = swapChainExtent.height;
	VkDeviceSize size = VkDeviceSize(w) * h * bytesPerPixel;

	VkBuffer staging; VkDeviceMemory stagingMem;
	createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, staging, stagingMem);

	VkCommandBuffer cmd = beginSingleTimeCommands();
	VkBufferImageCopy region{};
	region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.imageExtent = { w, h, 1 };
	vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, staging, 1, &region);
	endSingleTimeCommands(cmd);

	void* mapped; vkMapMemory(device, stagingMem, 0, size, 0, &mapped);
	const uint64_t* words = static_cast<const uint64_t*>(mapped);
	uint64_t hsh = 1469598103934665603ull;
	for (size_t i = 0; i < size / 8; ++i) { hsh ^= words[i]; hsh *= 1099511628211ull; }
	vkUnmapMemory(device, stagingMem);
	vkDestroyBuffer(device, staging, nullptr);
	vkFreeMemory(device, stagingMem, nullptr);
	return hsh;
}

void application::applyEvalPose()
{
	if (EVAL_POSE == 0)
	{
		camera.position = glm::vec3(2.26706, 1.03305, 1.17492);
		camera.yaw = glm::radians(-135.222);
		camera.pitch = glm::radians(-4.826);
	}
	else
	{
		camera.position = glm::vec3(1.40433, 0.55396, 1.92104);
		camera.yaw = glm::radians(-135.967);
		camera.pitch = glm::radians(-26.885);
	}
	updateCameraVectors();
	historyInitialized = false;     // previous matrices = current on the next frame
}

void application::runStepEvaluation()
{
	const std::vector<uint32_t> after = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 };
	const uint32_t warmup = 128, L = EVAL_LINEAR_OUTPUT;

	struct stepCfg { const char* name; float before, after; };
	for (const stepCfg& s : std::initializer_list<stepCfg>{ { "up", 1.0f, 4.0f }, { "down", 1.0f, 0.25f } })
	{
		const std::string p = std::string("eval/s_") + s.name;
		const std::string ra = std::string("eval/sref_") + s.name + "_a.bin";
		const std::string rb = std::string("eval/sref_") + s.name + "_b.bin";
		applyEvalPose();
		if (!std::filesystem::exists(ra)) captureReference(REF_FRAMES_STATIC, L | lightScaleBits(s.after), 9000000, ra);
		if (!std::filesystem::exists(rb)) captureReference(REF_FRAMES_STATIC, L | lightScaleBits(s.after), 9500000, rb);

		if (EVAL_RUN_STEP)
		{
			captureLightStepTrial("oracle", 5, L, warmup, s.before, s.after, true, after, p);
			captureLightStepTrial("default", 5, L, warmup, s.before, s.after, false, after, p);
			captureLightStepTrial("clamp", 5, L | EVAL_NEIGHBOR_CLAMP, warmup, s.before, s.after, false, after, p);
			captureLightStepTrial("temporal", 0, L, warmup, s.before, s.after, false, after, p);
			captureLightStepTrial("orig", 5, ORIG_FLAGS, warmup, s.before, s.after, false, after, p);
		}
		if (EVAL_RUN_CAP)
		{
			for (uint32_t c : { 16u, 32u, 64u })
				captureLightStepTrial("cap" + std::to_string(c), 5, L | capBits(c), warmup, s.before, s.after, false, after, p);
			for (uint32_t c : { 16u, 32u })
				captureLightStepTrial("capS" + std::to_string(c), 5, L | capBits(c) | EVAL_CAP_SCALED_FLOOR, warmup, s.before, s.after, false, after, p);
		}
	}
}
void application::captureLightStepTrial(const std::string& tag, int lastPass, uint32_t flags, uint32_t warmup, float scaleBefore, float scaleAfter, bool oracleReset, const std::vector<uint32_t>& after, const std::string& prefix)
{
	applyEvalPose();                    // static camera, previous matrices = current
	evalLastPass = lastPass;
	resetHistory();
	frameCounter = 0; totalFrameCount = 0;

	size_t next = 0;
	for (uint32_t f = 1; f <= warmup + after.back(); ++f)
	{
		const bool stepped = f > warmup;
		evalFlags = flags | lightScaleBits(stepped ? scaleAfter : scaleBefore);
		if (oracleReset && f == warmup + 1) { historyInitialized = false; resetHistory(); }

		glfwPollEvents();
		drawFrameRayTracing();
		vkDeviceWaitIdle(device);

		const bool pre = (f == warmup);
		const bool post = stepped && next < after.size() && (f - warmup) == after[next];
		if (pre || post)
		{
			VkImage img = (lastPass % 2 == 0) ? computeImageA : computeImageB;
			writeRaw(prefix + "_" + tag + "_k" + std::to_string(f - warmup) + ".bin", readbackRGBA16F(img));
			if (post) ++next;
		}
	}
}

void application::runBenchmark()
{
	if (swapChainExtent.width != benchWidth || swapChainExtent.height != benchHeight)
		throw std::runtime_error("bench: swapchain is " + std::to_string(swapChainExtent.width) + "x" +
			std::to_string(swapChainExtent.height) + ", not the requested size");

	applyEvalPose();
	evalMode = true;                 // freezes input
	evalLastPass = 5;
	resetHistory();
	frameCounter = 0; totalFrameCount = 0;

	struct Config { const char* name; uint32_t flags; std::vector<double> t[4]; };   // rt, compute, ui, total
	Config configs[3];
	configs[0].name = "default";       configs[0].flags = 0;
	configs[1].name = "old_filter";    configs[1].flags = OLD_FILTER;
	configs[2].name = "area_sampling"; configs[2].flags = EVAL_AREA_SAMPLING;

	constexpr int ROUNDS = 5, WARMUP = 60, FRAMES = 100;   // interleaved, so thermal drift hits all three
	for (int round = 0; round < ROUNDS; ++round)
		for (Config& c : configs)
		{
			evalFlags = c.flags;
			for (int f = 0; f < WARMUP + FRAMES; ++f)
			{
				glfwPollEvents();
				vkWaitForFences(device, 1, &inFlightFences[currentFrame], VK_TRUE, UINT64_MAX);
				uint64_t q[6] = {};   // from the frame that last used this slot
				const VkResult r = vkGetQueryPoolResults(device, timeStampQueryPools[currentFrame], 0, 6,
					sizeof(q), q, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
				if (f >= WARMUP && r == VK_SUCCESS)
				{
					auto ms = [&](int a, int b) { return double(q[b] - q[a]) * timestampPeriod / 1e6; };
					const double rt = ms(0, 1), cs = ms(2, 3), ui = ms(4, 5);
					c.t[0].push_back(rt); c.t[1].push_back(cs); c.t[2].push_back(ui);
					c.t[3].push_back(rt + cs + ui);
				}
				drawFrameRayTracing();
			}
		}
	vkDeviceWaitIdle(device);

	std::filesystem::create_directories("results");
	const bool header = !std::filesystem::exists("results/bench.csv");
	std::ofstream out("results/bench.csv", std::ios::app);
	if (header) out << "res,config,n,rt_mean,rt_std,cs_mean,cs_std,ui_mean,ui_std,total_mean,total_std\n";

	const std::string res = std::to_string(benchWidth) + "x" + std::to_string(benchHeight);
	for (const Config& c : configs)
	{
		out << res << ',' << c.name << ',' << c.t[0].size();
		std::printf("%s %-14s n=%zu", res.c_str(), c.name, c.t[0].size());
		for (const auto& v : c.t)
		{
			double mean = 0, var = 0;
			for (double x : v) mean += x / v.size();
			for (double x : v) var += (x - mean) * (x - mean) / (v.size() - 1);
			out << ',' << mean << ',' << std::sqrt(var);
			std::printf("  %.3f+-%.3f", mean, std::sqrt(var));
		}
		out << '\n';
		std::printf("\n");
	}
}