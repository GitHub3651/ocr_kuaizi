#include "circledetector.h"
#include <iostream>

// 构造函数
CircleDetector::CircleDetector()
    : saturationMin_(120), hueMin_(20), hueMax_(70), morphKernelSize_(5) {
}

// 析构函数
CircleDetector::~CircleDetector() {
}

// 设置HSV阈值
void CircleDetector::setHSVThresholds(int satMin, int hueMin, int hueMax) {
    saturationMin_ = satMin;
    hueMin_ = hueMin;
    hueMax_ = hueMax;
}

// 设置形态学运算核大小
void CircleDetector::setMorphologyKernelSize(int kernelSize) {
    morphKernelSize_ = kernelSize;
}

// 获取结果图像
cv::Mat CircleDetector::getResultImage() const {
    return resultImage_;
}

// 保存结果图像
bool CircleDetector::saveResultImage(const std::string& filename) const {
    if (resultImage_.empty()) {
        std::cerr << "没有结果图像可保存！" << std::endl;
        return false;
    }
    return cv::imwrite(filename, resultImage_);
}

// HSV颜色过滤
//cv::Mat CircleDetector::hsvColorFilter(const cv::Mat& image) {

//    // 转换为HSV
//    cv::Mat hsvImage;
//    cv::cvtColor(image, hsvImage, cv::COLOR_BGR2HSV);
//    // 分离HSV通道
//    std::vector<cv::Mat> hsvChannels;
//    cv::split(hsvImage, hsvChannels);
//    cv::Mat h = hsvChannels[0]; // 色调 (0-180)
//    cv::Mat s = hsvChannels[1]; // 饱和度 (0-255)
//    // 创建二值化图像
//    cv::Mat binaryImage = cv::Mat::zeros(h.size(), CV_8UC1);
//    // 应用规则: s > saturationMin_ && hueMin_ < h < hueMax_
//    for (int i = 0; i < h.rows; ++i) {
//        for (int j = 0; j < h.cols; ++j) {
//            uchar s_val = s.at<uchar>(i, j);
//            uchar h_val = h.at<uchar>(i, j);
//            if (s_val > saturationMin_ && h_val > hueMin_ && h_val < hueMax_) {
//                binaryImage.at<uchar>(i, j) = 255;
//            }
//        }
//    }
//    return binaryImage;
//}

cv::Mat CircleDetector::hsvColorFilter(const cv::Mat& image) {
    // 增加高斯模糊预处理
        cv::Mat blurred;
        cv::GaussianBlur(image, blurred, cv::Size(5, 5), 1.5);

        cv::Mat hsvImage;
        cv::cvtColor(blurred, hsvImage, cv::COLOR_BGR2HSV);

        cv::Mat binaryImage;
        cv::inRange(hsvImage,
                    cv::Scalar(hueMin_, saturationMin_, 0),
                    cv::Scalar(hueMax_, 255, 255),
                    binaryImage);

        return binaryImage;
}



cv::Mat CircleDetector::morphologyOperation(const cv::Mat& binaryImage) {
    // 使用椭圆核进行形态学操作
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                               cv::Size(morphKernelSize_, morphKernelSize_));

    // 改进的形态学处理流程
    cv::Mat processed;

    // 先进行开运算去除小噪声
    cv::morphologyEx(binaryImage, processed, cv::MORPH_OPEN, kernel, cv::Point(-1,-1), 2);

    // 然后进行闭运算填充小孔洞
    cv::Mat closeKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7,7));
    cv::morphologyEx(processed, processed, cv::MORPH_CLOSE, closeKernel, cv::Point(-1,-1), 2);

    return processed;
}

// 计算圆形度量
void CircleDetector::calculateCircleMetrics(const std::vector<cv::Point>& contour,
                                            double& area,
                                            double& circularity,
                                            double& areaRatio,
                                            double& axisRatio,
                                            cv::Point2f& center,
                                            float& radius) {
    // 计算轮廓面积
    area = cv::contourArea(contour);


    // 计算圆度
    double perimeter = cv::arcLength(contour, true);
    if (perimeter > 0) {
        circularity = 4 * CV_PI * area / (perimeter * perimeter);
    } else {
        circularity = 0;
    }

    // 计算最小外接圆
    cv::minEnclosingCircle(contour, center, radius);
    double circleArea = CV_PI * radius * radius;
    if (circleArea > 0) {
        areaRatio = area / circleArea;
    } else {
        areaRatio = 0;
    }

    // 计算拟合椭圆的轴比
    axisRatio = 1.0;
    if (contour.size() >= 5) { // 椭圆拟合至少需要5个点
        try {
            cv::RotatedRect ellipse = cv::fitEllipse(contour);
            double majorAxis = std::max(ellipse.size.width, ellipse.size.height);
            double minorAxis = std::min(ellipse.size.width, ellipse.size.height);
            if (majorAxis > 0) {
                axisRatio = minorAxis / majorAxis;
            }
        } catch (const cv::Exception& e) {
            // 椭圆拟合失败，保持默认值
            axisRatio = 0.0;
        }
    }
}


// 简化后的 drawResults 函数 - 只绘制轮廓，不显示文字
cv::Mat CircleDetector::drawResults(const cv::Mat& image, const std::vector<CircleInfo>& circles) {
    cv::Mat resultImage = image.clone();

    for (size_t i = 0; i < circles.size(); i++) {
        const CircleInfo& circle = circles[i];

        // 绘制检测到的圆形轮廓
        if (!circle.contour.empty()) {
            std::vector<std::vector<cv::Point>> contours = {circle.contour};
            cv::drawContours(resultImage, contours, 0, cv::Scalar(0, 255, 0), 3); // 绿色轮廓
        }

        // 标记圆心
        cv::circle(resultImage, circle.center, 5, cv::Scalar(0, 0, 255), -1); // 红色圆心
    }

    return resultImage;
}


int CircleDetector::detectCircles(const cv::Mat& image,
                                  std::vector<CircleInfo>& circleResults,
                                  double minArea,
                                  double circularityThresh,
                                  double areaRatioThresh,
                                  double axisRatioMin,
                                  double axisRatioMax,
                                  bool showResults) {

    if (image.empty()) {
        std::cerr << "输入图像为空！" << std::endl;
        return 0;
    }

    // 清空结果向量
    circleResults.clear();

    //降采样
    cv::Mat processImage;
    double scale = 0.5;
    cv::resize(image, processImage, cv::Size(), scale, scale, cv::INTER_LINEAR);

    // 1. HSV颜色过滤
    cv::Mat binaryImage = hsvColorFilter(processImage);
    //cv::Mat binaryImage = hsvColorFilter(image);

//    // 2. 形态学运算
//    cv::Mat opened = morphologyOperation(binaryImage);

    // 3. 轮廓检测
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binaryImage.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    // 4. 圆形检测
    int circleCount = 0;

    for (size_t i = 0; i < contours.size(); i++) {
        double area, circularity, areaRatio, axisRatio;
        cv::Point2f center;
        float radius;

        // 计算各种度量
        calculateCircleMetrics(contours[i], area, circularity, areaRatio, axisRatio, center, radius);

        // 过滤太小的轮廓
        if (area < minArea) continue;

        //
        CircleInfo circleInfo(center, radius, area, circularity, areaRatio, axisRatio, contours[i]);
        circleResults.push_back(circleInfo);

        // 判断是否符合条件
        if (circularity > circularityThresh &&
                areaRatio > areaRatioThresh &&
                axisRatio > axisRatioMin &&
                axisRatio < axisRatioMax) {

            circleCount++;  // 只计数符合条件的


        }

//        // 绘制结果
//        resultImage_ = drawResults(processImage, circleResults);

        // 显示结果
        if (showResults) {
//            cv::namedWindow("圆形检测结果", cv::WINDOW_NORMAL);
//            cv::imshow("圆形检测结果", resultImage_);
//            cv::resizeWindow("圆形检测结果", 600, 400);

//            cv::namedWindow("HSV二值化结果", cv::WINDOW_NORMAL);
//            cv::imshow("HSV二值化结果", binaryImage);
//            cv::resizeWindow("HSV二值化结果", 600, 400);

//            cv::namedWindow("开运算结果", cv::WINDOW_NORMAL);
//            cv::imshow("开运算结果", opened);
//            cv::resizeWindow("开运算结果", 600, 400);
        }


    }
    return circleCount;  // 返回符合条件的数量
}

// 简化版检测函数
int CircleDetector::detectCirclesSimple(const cv::Mat& image, const std::string& windowName) {
    std::vector<CircleInfo> circles;

    // 调用检测函数，不显示中间结果
    int count = detectCircles(image, circles, 1000, 0.7, 0.7, 0.8, false);

    // 显示最终结果
    if (!resultImage_.empty()) {
        cv::namedWindow(windowName, cv::WINDOW_NORMAL);
        cv::imshow(windowName, resultImage_);
        cv::resizeWindow(windowName, 800, 600);
    }

    return count;
}

// 全局便利函数实现
namespace CircleDetection {
int quickDetect(const cv::Mat& image, std::vector<CircleInfo>& circles, bool showResult) {
    CircleDetector detector;
    int count = detector.detectCircles(image, circles, 1000, 0.7, 0.7, 0.8, showResult);
    return count;
}
}








//lab版本
//#include "circledetector.h"
//#include <iostream>

//// 构造函数：初始化LAB默认阈值（可根据需求调整）
//CircleDetector::CircleDetector()
//    : lMin_(0), lMax_(255),       // L通道默认全范围（亮度）
//      aMin_(-128), aMax_(127),    // A通道默认全范围（绿-红）
//      bMin_(-128), bMax_(127),    // B通道默认全范围（蓝-黄）
//      morphKernelSize_(5) {       // 形态学核默认大小
//}

//// 析构函数
//CircleDetector::~CircleDetector() {}

//// 设置LAB阈值
//void CircleDetector::setLABThresholds(int lMin, int lMax, int aMin, int aMax, int bMin, int bMax) {
//    lMin_ = lMin;
//    lMax_ = lMax;
//    aMin_ = aMin;
//    aMax_ = aMax;
//    bMin_ = bMin;
//    bMax_ = bMax;
//}

//// 设置形态学核大小
//void CircleDetector::setMorphologyKernelSize(int kernelSize) {
//    if (kernelSize > 0 && kernelSize % 2 == 1) {  // 确保核大小为正奇数
//        morphKernelSize_ = kernelSize;
//    }
//}

//// 获取结果图像
//cv::Mat CircleDetector::getResultImage() const {
//    return resultImage_;
//}

//// 保存结果图像
//bool CircleDetector::saveResultImage(const std::string& filename) const {
//    if (resultImage_.empty()) {
//        std::cerr << "错误：结果图像为空，无法保存！" << std::endl;
//        return false;
//    }
//    return cv::imwrite(filename, resultImage_);
//}

//// LAB颜色过滤（核心颜色提取）
//cv::Mat CircleDetector::labColorFilter(const cv::Mat& image) {
//    if (image.empty()) {
//        return cv::Mat();
//    }

//    // 高斯模糊去噪
//    cv::Mat blurred;
//    cv::GaussianBlur(image, blurred, cv::Size(5, 5), 1.5);

//    // 转换为LAB颜色空间（关键：使用cv::COLOR_BGR2LAB）
//    cv::Mat labImage;
//    cv::cvtColor(blurred, labImage, cv::COLOR_BGR2Lab);  // 确保OpenCV版本支持

//    // 根据LAB阈值生成二值图像
//    cv::Mat binaryImage;
//    // inRange函数：保留在阈值范围内的像素（255），其他为0
//    cv::inRange(labImage,
//                cv::Scalar(lMin_, aMin_, bMin_),  // 下界
//                cv::Scalar(lMax_, aMax_, bMax_),  // 上界
//                binaryImage);

//    return binaryImage;
//}

//// 形态学处理（去除噪声和填充孔洞）
//cv::Mat CircleDetector::morphologyOperation(const cv::Mat& binaryImage) {
//    if (binaryImage.empty()) {
//        return cv::Mat();
//    }

//    // 椭圆结构元素（适合圆形检测）
//    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
//                                               cv::Size(morphKernelSize_, morphKernelSize_));

//    cv::Mat processed;
//    // 开运算：去除小噪声
//    cv::morphologyEx(binaryImage, processed, cv::MORPH_OPEN, kernel, cv::Point(-1, -1), 2);
//    // 闭运算：填充孔洞
//    cv::Mat closeKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
//    cv::morphologyEx(processed, processed, cv::MORPH_CLOSE, closeKernel, cv::Point(-1, -1), 2);

//    return processed;
//}

//// 计算圆形度量（判断是否为圆形）
//void CircleDetector::calculateCircleMetrics(const std::vector<cv::Point>& contour,
//                                            double& area,
//                                            double& circularity,
//                                            double& areaRatio,
//                                            double& axisRatio,
//                                            cv::Point2f& center,
//                                            float& radius) {
//    // 计算轮廓面积
//    area = cv::contourArea(contour);

//    // 计算圆度（圆形的圆度接近1）
//    double perimeter = cv::arcLength(contour, true);  // 闭合轮廓周长
//    circularity = (perimeter > 0) ? (4 * CV_PI * area) / (perimeter * perimeter) : 0;

//    // 最小外接圆
//    cv::minEnclosingCircle(contour, center, radius);
//    double circleArea = CV_PI * radius * radius;
//    areaRatio = (circleArea > 0) ? (area / circleArea) : 0;  // 轮廓面积/外接圆面积（接近1为圆形）

//    // 椭圆拟合轴比（短轴/长轴，接近1为圆形）
//    axisRatio = 1.0;
//    if (contour.size() >= 5) {  // 椭圆拟合至少需要5个点
//        try {
//            cv::RotatedRect ellipse = cv::fitEllipse(contour);
//            double majorAxis = std::max(ellipse.size.width, ellipse.size.height);
//            double minorAxis = std::min(ellipse.size.width, ellipse.size.height);
//            axisRatio = (majorAxis > 0) ? (minorAxis / majorAxis) : 0;
//        } catch (const cv::Exception& e) {
//            axisRatio = 0.0;  // 拟合失败
//        }
//    }
//}

//// 绘制检测结果
//cv::Mat CircleDetector::drawResults(const cv::Mat& image, const std::vector<CircleInfo>& circles) {
//    cv::Mat result = image.clone();
//    for (const auto& circle : circles) {
//        // 绘制轮廓
//        if (!circle.contour.empty()) {
//            std::vector<std::vector<cv::Point>> contours = {circle.contour};
//            cv::drawContours(result, contours, 0, cv::Scalar(0, 255, 0), 2);  // 绿色轮廓
//        }
//        // 绘制圆心
//        cv::circle(result, circle.center, 3, cv::Scalar(0, 0, 255), -1);  // 红色圆心
//    }
//    return result;
//}

//// 核心检测函数
//int CircleDetector::detectCircles(const cv::Mat& image,
//                                 std::vector<CircleInfo>& circleResults,
//                                 double minArea,
//                                 double circularityThresh,
//                                 double areaRatioThresh,
//                                 double axisRatioMin,
//                                 double axisRatioMax,
//                                 bool showResults) {
//    if (image.empty()) {
//        std::cerr << "错误：输入图像为空！" << std::endl;
//        return 0;
//    }

//    circleResults.clear();  // 清空结果

//    // 降采样（加快处理速度）
//    cv::Mat processImage;
//    double scale = 0.5;
//    cv::resize(image, processImage, cv::Size(), scale, scale, cv::INTER_LINEAR);

//    // 1. LAB颜色过滤
//    cv::Mat binaryImage = labColorFilter(processImage);
//    if (binaryImage.empty()) {
//        std::cerr << "错误：颜色过滤失败！" << std::endl;
//        return 0;
//    }

//    // 2. 形态学处理
//    cv::Mat morphImage = morphologyOperation(binaryImage);
//    if (morphImage.empty()) {
//        std::cerr << "错误：形态学处理失败！" << std::endl;
//        return 0;
//    }

//    // 3. 提取轮廓
//    std::vector<std::vector<cv::Point>> contours;
//    cv::findContours(morphImage.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

//    // 4. 筛选圆形轮廓
//    int validCount = 0;
//    for (const auto& contour : contours) {
//        double area, circularity, areaRatio, axisRatio;
//        cv::Point2f center;
//        float radius;

//        // 计算圆形度量
//        calculateCircleMetrics(contour, area, circularity, areaRatio, axisRatio, center, radius);

//        // 过滤面积过小的轮廓
//        if (area < minArea) {
//            continue;
//        }

//        // 保存轮廓信息（无论是否符合圆形条件）
//        CircleInfo info(center, radius, area, circularity, areaRatio, axisRatio, contour);
//        circleResults.push_back(info);

//        // 筛选符合圆形条件的轮廓
//        if (circularity > circularityThresh &&
//            areaRatio > areaRatioThresh &&
//            axisRatio >= axisRatioMin &&
//            axisRatio <= axisRatioMax) {
//            validCount++;
//        }
//    }

//    // 绘制结果图像
//    resultImage_ = drawResults(processImage, circleResults);

//    // 显示中间结果（如果需要）
//    if (showResults) {
//        cv::namedWindow("LAB二值化", cv::WINDOW_NORMAL);
//        cv::imshow("LAB二值化", binaryImage);
//        cv::resizeWindow("LAB二值化", 600, 400);

//        cv::namedWindow("形态学处理", cv::WINDOW_NORMAL);
//        cv::imshow("形态学处理", morphImage);
//        cv::resizeWindow("形态学处理", 600, 400);

//        cv::namedWindow("检测结果", cv::WINDOW_NORMAL);
//        cv::imshow("检测结果", resultImage_);
//        cv::resizeWindow("检测结果", 600, 400);

//        cv::waitKey(1);  // 刷新窗口
//    }

//    return validCount;  // 返回符合条件的圆形数量
//}









