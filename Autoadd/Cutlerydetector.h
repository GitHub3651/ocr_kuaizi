#ifndef CUTLERYDETECTOR_H
#define CUTLERYDETECTOR_H

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>
#include <map>
#include <mutex>
#include <memory>

// 检测信息结构
struct DetectionInfo {
    int classId;
    std::string className;
    float confidence;
    cv::Rect box;

    DetectionInfo(int id, const std::string& name, float conf, const cv::Rect& bbox)
        : classId(id), className(name), confidence(conf), box(bbox) {}
};

// 检测结果结构
struct DetectionResult {
    std::vector<DetectionInfo> detections;
    cv::Mat resultImage;
    int chopsticksCount = 0;
    int spoonsCount = 0;
    std::map<std::string, int> allCounts;
};

class CutleryDetector {
public:
    CutleryDetector();
    ~CutleryDetector();

    // 模型加载
    bool loadModel(const std::string& modelPath);

    // 参数设置
    void setConfidenceThreshold(float confThres);
    void setIOUThreshold(float iouThres);
    void setInputSize(int width, int height);

    // 获取类别名称
    std::vector<std::string> getClassNames() const;

    // 主检测函数
    bool detectImage(const cv::Mat& image, DetectionResult& result, bool drawResults = true);

    // 简化版检测函数
    bool detectCutlery(const cv::Mat& image, int& chopsticksCount, int& spoonsCount, bool showResult = false);

    // 线程安全版本
    bool detectImageThreadSafe(const cv::Mat& image, DetectionResult& result, bool drawResults = true);

    // 保存结果图像
    bool saveResultImage(const std::string& filename, const cv::Mat& resultImage) const;

private:
    // ONNX Runtime相关
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
    std::vector<int64_t> input_shape_;

    // 检测参数
    float confThreshold_;
    float iouThreshold_;
    int inputWidth_;
    int inputHeight_;
    bool modelLoaded_;

    // 类别名称
    std::vector<std::string> classNames_;

    // 线程安全
    std::mutex mutex_;

    // 常量定义
    static constexpr int NUM_CLASSES = 3;  // 实际训练的模型有3个类别
    static constexpr float SCALE_FACTOR = 1.0f / 255.0f;

    // 私有方法
    cv::Mat preprocess(const cv::Mat& image);
    std::vector<DetectionInfo> postProcess(float* output, const cv::Size& originalSize);
    void applyNMS(std::vector<int>& classIds, std::vector<float>& confidences,
                  std::vector<cv::Rect>& boxes, std::vector<int>& indices);
    cv::Mat drawDetections(const cv::Mat& image, const std::vector<DetectionInfo>& detections);
    void countClasses(const std::vector<DetectionInfo>& detections, DetectionResult& result);
    float calculateIoU(const cv::Rect& box1, const cv::Rect& box2);
};

// 全局便利函数命名空间
namespace CutleryDetection {
bool quickDetect(const cv::Mat& image, int& chopsticksCount, int& spoonsCount,
                 const std::string& modelPath = "best.onnx", bool showResult = false);
}

#endif // CUTLERYDETECTOR_H
