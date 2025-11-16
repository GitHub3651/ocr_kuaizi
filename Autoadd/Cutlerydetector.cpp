#include "CutleryDetector.h"
#include <iostream>
#include <algorithm>
#include <cstring>

// 构造函数
CutleryDetector::CutleryDetector()
    : confThreshold_(0.25f), iouThreshold_(0.45f),
      inputWidth_(640), inputHeight_(640), modelLoaded_(false) {

    // 初始化ONNX Runtime环境
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "CutleryDetector");
    input_shape_ = {1, 3, 640, 640};

    // 默认类别名称 - 匹配训练时的yaml配置
    classNames_ = {"spoon", "www", "chop"};  // 0: 勺子, 1: www(?), 2: 筷子
}

// 析构函数
CutleryDetector::~CutleryDetector() {
    // 清理输入输出名称
    for (auto name : input_names_) {
        delete[] name;
    }
    for (auto name : output_names_) {
        delete[] name;
    }
}

// 加载YOLO模型
bool CutleryDetector::loadModel(const std::string& modelPath) {
    try {
        // 创建会话选项
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        // 加载模型
        std::wstring wideModelPath(modelPath.begin(), modelPath.end());
        session_ = std::make_unique<Ort::Session>(*env_, wideModelPath.c_str(), session_options);

        // 清理旧的名称
        for (auto name : input_names_) delete[] name;
        for (auto name : output_names_) delete[] name;
        input_names_.clear();
        output_names_.clear();

        // 获取输入输出名称 - 兼容ONNX Runtime 1.8.1
        Ort::AllocatorWithDefaultOptions allocator;

        // 输入名称
        size_t num_input_nodes = session_->GetInputCount();
        for (size_t i = 0; i < num_input_nodes; i++) {
            char* input_name = session_->GetInputName(i, allocator);
            size_t name_len = strlen(input_name);
            char* name_str = new char[name_len + 1];

#ifdef _MSC_VER
            strcpy_s(name_str, name_len + 1, input_name);
#else
            strcpy(name_str, input_name);
#endif
            input_names_.push_back(name_str);
        }

        // 输出名称
        size_t num_output_nodes = session_->GetOutputCount();
        for (size_t i = 0; i < num_output_nodes; i++) {
            char* output_name = session_->GetOutputName(i, allocator);
            size_t name_len = strlen(output_name);
            char* name_str = new char[name_len + 1];

#ifdef _MSC_VER
            strcpy_s(name_str, name_len + 1, output_name);
#else
            strcpy(name_str, output_name);
#endif
            output_names_.push_back(name_str);
        }

        modelLoaded_ = true;
        std::cout << "Model loaded successfully with ONNX Runtime: " << modelPath << std::endl;
        if (!input_names_.empty()) {
            std::cout << "Input name: " << input_names_[0] << std::endl;
        }
        if (!output_names_.empty()) {
            std::cout << "Output name: " << output_names_[0] << std::endl;
        }
        return true;

    } catch (const std::exception& e) {
        std::cerr << "Failed to load model with ONNX Runtime: " << e.what() << std::endl;
        modelLoaded_ = false;
        return false;
    }
}

// 设置置信度阈值
void CutleryDetector::setConfidenceThreshold(float confThres) {
    confThreshold_ = confThres;
}

// 设置IOU阈值
void CutleryDetector::setIOUThreshold(float iouThres) {
    iouThreshold_ = iouThres;
}

// 设置输入尺寸
void CutleryDetector::setInputSize(int width, int height) {
    inputWidth_ = width;
    inputHeight_ = height;
    input_shape_ = {1, 3, height, width};
}

// 获取类别名称
std::vector<std::string> CutleryDetector::getClassNames() const {
    return classNames_;
}

// 主检测函数
bool CutleryDetector::detectImage(const cv::Mat& image, DetectionResult& result, bool drawResults) {
    if (!modelLoaded_) {
        std::cerr << "Model not loaded!" << std::endl;
        return false;
    }

    if (image.empty()) {
        std::cerr << "Input image is empty!" << std::endl;
        return false;
    }

    // 清空结果
    result = DetectionResult();

    try {
        // 1. 图像预处理
        cv::Mat input_blob = preprocess(image);

        // 2. 准备输入tensor
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                    memory_info,
                    (float*)input_blob.data,
                    input_blob.total(),
                    input_shape_.data(),
                    input_shape_.size()
                    );

        // 3. 执行推理
        auto outputs = session_->Run(Ort::RunOptions{nullptr},
                                     input_names_.data(), &input_tensor, 1,
                                     output_names_.data(), 1);

        // 4. 后处理
        float* output_data = outputs[0].GetTensorMutableData<float>();
        result.detections = postProcess(output_data, image.size());

        // 5. 统计类别数量
        countClasses(result.detections, result);

        // 6. 绘制结果
        if (drawResults) {
            result.resultImage = drawDetections(image, result.detections);
        } else {
            result.resultImage = image.clone();
        }

        return true;

    } catch (const std::exception& e) {
        std::cerr << "Detection error: " << e.what() << std::endl;
        return false;
    }
}

// 简化版检测函数
bool CutleryDetector::detectCutlery(const cv::Mat& image, int& chopsticksCount,
                                    int& spoonsCount, bool showResult) {
    DetectionResult result;
    bool success = detectImage(image, result, showResult);

    if (success) {
        chopsticksCount = result.chopsticksCount;
        spoonsCount = result.spoonsCount;

        if (showResult && !result.resultImage.empty()) {
            cv::namedWindow("Detection Results", cv::WINDOW_NORMAL);
            cv::imshow("Detection Results", result.resultImage);
            cv::resizeWindow("Detection Results", 800, 600);
        }
    }

    return success;
}

// 线程安全的检测函数
bool CutleryDetector::detectImageThreadSafe(const cv::Mat& image, DetectionResult& result,
                                            bool drawResults) {
    std::lock_guard<std::mutex> lock(mutex_);
    return detectImage(image, result, drawResults);
}

// 图像预处理
cv::Mat CutleryDetector::preprocess(const cv::Mat& image) {
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(inputWidth_, inputHeight_));

    cv::Mat blob;
    cv::dnn::blobFromImage(resized, blob, SCALE_FACTOR, cv::Size(inputWidth_, inputHeight_), cv::Scalar(), true, false);

    return blob;
}

// YOLOv8 后处理
std::vector<DetectionInfo> CutleryDetector::postProcess(float* output, const cv::Size& originalSize) {
    std::vector<DetectionInfo> detections;
    std::vector<int> classIds;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    // YOLOv8输出格式: [1, 7, 8400] 对于3类检测
    // 7 = 4(bbox) + 3(classes)
    int num_boxes = 8400;
    int output_size = 4 + NUM_CLASSES;

    float scaleX = static_cast<float>(originalSize.width) / inputWidth_;
    float scaleY = static_cast<float>(originalSize.height) / inputHeight_;

    // 遍历每个检测框 - YOLOv8输出是转置的格式 [1, 7, 8400]
    for (int i = 0; i < num_boxes; i++) {
        // 获取bbox坐标 (center_x, center_y, width, height)
        float centerX = output[i];                    // x center
        float centerY = output[num_boxes + i];        // y center
        float width = output[2 * num_boxes + i];      // width
        float height = output[3 * num_boxes + i];     // height

        // 找到最大置信度的类别
        float maxClassScore = 0;
        int classId = -1;
        for (int j = 0; j < NUM_CLASSES; j++) {
            float classScore = output[(4 + j) * num_boxes + i];
            if (classScore > maxClassScore) {
                maxClassScore = classScore;
                classId = j;
            }
        }

        // 置信度过滤
        if (maxClassScore > confThreshold_) {
            // 转换为左上角坐标
            int left = static_cast<int>((centerX - width / 2) * scaleX);
            int top = static_cast<int>((centerY - height / 2) * scaleY);
            int boxWidth = static_cast<int>(width * scaleX);
            int boxHeight = static_cast<int>(height * scaleY);

            // 确保边界框在图像范围内
            left = std::max(0, left);
            top = std::max(0, top);
            boxWidth = std::min(boxWidth, originalSize.width - left);
            boxHeight = std::min(boxHeight, originalSize.height - top);

            if (boxWidth > 0 && boxHeight > 0) {
                classIds.push_back(classId);
                confidences.push_back(maxClassScore);
                boxes.push_back(cv::Rect(left, top, boxWidth, boxHeight));
            }
        }
    }

    // 非极大值抑制
    std::vector<int> indices;
    applyNMS(classIds, confidences, boxes, indices);

    // 构建最终检测结果
    for (int idx : indices) {
        int classId = classIds[idx];
        std::string className = (classId < classNames_.size()) ?
                    classNames_[classId] : "unknown";
        detections.emplace_back(classId, className, confidences[idx], boxes[idx]);
    }

    return detections;
}

// 非极大值抑制
void CutleryDetector::applyNMS(std::vector<int>& classIds,
                               std::vector<float>& confidences,
                               std::vector<cv::Rect>& boxes,
                               std::vector<int>& indices) {
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold_, iouThreshold_, indices);
}

// 绘制检测结果
cv::Mat CutleryDetector::drawDetections(const cv::Mat& image,
                                        const std::vector<DetectionInfo>& detections) {
    cv::Mat resultImage = image.clone();

    // 定义颜色（BGR格式）- 匹配3个类别
    std::vector<cv::Scalar> colors = {
        cv::Scalar(0, 255, 0),    // 绿色 - spoon (勺子)
        cv::Scalar(0, 0, 255),    // 红色 - www (未知物体)
        cv::Scalar(255, 0, 0)     // 蓝色 - chop (筷子)
    };

    for (const auto& det : detections) {
        // 选择颜色
        cv::Scalar color = (det.classId < colors.size()) ?
                    colors[det.classId] : cv::Scalar(0, 0, 255);

        // 绘制边界框
        cv::rectangle(resultImage, det.box, color, 2);

        // 准备标签文本
        std::string label = det.className + " " +
                cv::format("%.2f", det.confidence);

        // 计算文本大小
        int baseLine;
        cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                             0.5, 1, &baseLine);

        // 绘制标签背景
        int top = std::max(det.box.y, labelSize.height);
        cv::rectangle(resultImage,
                      cv::Point(det.box.x, top - labelSize.height),
                      cv::Point(det.box.x + labelSize.width, top + baseLine),
                      color, cv::FILLED);

        // 绘制标签文本
        cv::putText(resultImage, label, cv::Point(det.box.x, top),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }

    return resultImage;
}

// 统计类别数量
void CutleryDetector::countClasses(const std::vector<DetectionInfo>& detections,
                                   DetectionResult& result) {
    result.chopsticksCount = 0;
    result.spoonsCount = 0;
    result.allCounts.clear();

    for (const auto& det : detections) {
        // 统计所有类别
        result.allCounts[det.className]++;

        // 根据实际训练的类别映射统计
        if (det.className == "spoon" || det.classId == 0) {
            result.spoonsCount++;  // 0: spoon
        } else if (det.className == "chop" || det.classId == 2) {
            result.chopsticksCount++;  // 2: chop (筷子)
        }
        // classId == 1 ("www") 暂时不统计，可能是其他物体
    }
}

// IoU计算
float CutleryDetector::calculateIoU(const cv::Rect& box1, const cv::Rect& box2) {
    int x1 = std::max(box1.x, box2.x);
    int y1 = std::max(box1.y, box2.y);
    int x2 = std::min(box1.x + box1.width, box2.x + box2.width);
    int y2 = std::min(box1.y + box1.height, box2.y + box2.height);

    if (x2 <= x1 || y2 <= y1) return 0.0f;

    float intersection = (x2 - x1) * (y2 - y1);
    float union_area = box1.area() + box2.area() - intersection;

    return intersection / union_area;
}

// 保存结果图像
bool CutleryDetector::saveResultImage(const std::string& filename,
                                      const cv::Mat& resultImage) const {
    if (resultImage.empty()) {
        std::cerr << "Result image is empty!" << std::endl;
        return false;
    }
    return cv::imwrite(filename, resultImage);
}

// 全局便利函数实现
namespace CutleryDetection {
bool quickDetect(const cv::Mat& image, int& chopsticksCount, int& spoonsCount,
                 const std::string& modelPath, bool showResult) {
    CutleryDetector detector;

    if (!detector.loadModel(modelPath)) {
        return false;
    }

    return detector.detectCutlery(image, chopsticksCount, spoonsCount, showResult);
}
}
