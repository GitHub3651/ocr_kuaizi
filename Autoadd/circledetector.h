#ifndef CIRCLEDETECTOR_H
#define CIRCLEDETECTOR_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <iomanip>

// 圆形信息结构体
struct CircleInfo {
    cv::Point2f center;        // 圆心
    float radius;              // 半径
    double area;               // 面积
    double circularity;        // 圆度
    double areaRatio;          // 面积比
    double axisRatio;          // 轴比
    std::vector<cv::Point> contour;  // 轮廓

    CircleInfo(cv::Point2f c, float r, double a, double circ, double ar, double axis,
               const std::vector<cv::Point>& cont)
        : center(c), radius(r), area(a), circularity(circ), areaRatio(ar),
          axisRatio(axis), contour(cont) {}
};

class CircleDetector {
public:
    CircleDetector();
    ~CircleDetector();

    // 设置HSV阈值
    void setHSVThresholds(int satMin, int hueMin, int hueMax);

    // 设置形态学运算核大小
    void setMorphologyKernelSize(int kernelSize);

    // 主检测函数
    int detectCircles(const cv::Mat& image,
                     std::vector<CircleInfo>& circleResults,
                     double minArea = 1000,
                     double circularityThresh = 0.7,
                     double areaRatioThresh = 0.7,
                     double axisRatioMin = 0.8,
                     double axisRatioMax = 1.0,
                     bool showResults = true);

    // 简化版检测函数
    int detectCirclesSimple(const cv::Mat& image, const std::string& windowName = "检测结果");

    // 获取结果图像
    cv::Mat getResultImage() const;

    // 保存结果图像
    bool saveResultImage(const std::string& filename) const;

private:
    // lab颜色过滤
    cv::Mat labColorFilter(const cv::Mat& image);

    // HSV颜色过滤
    cv::Mat hsvColorFilter(const cv::Mat& image);

    // 形态学运算
    cv::Mat morphologyOperation(const cv::Mat& binaryImage);

    // 【新增】轮廓平滑函数
    std::vector<cv::Point> smoothContour(const std::vector<cv::Point>& contour, double epsilon = 2.0);

    // 计算圆形度量
    void calculateCircleMetrics(const std::vector<cv::Point>& contour,
                               double& area,
                               double& circularity,
                               double& areaRatio,
                               double& axisRatio,
                               cv::Point2f& center,
                               float& radius);

    // 绘制结果
    cv::Mat drawResults(const cv::Mat& image, const std::vector<CircleInfo>& circles);

    // 成员变量
    int saturationMin_;
    int hueMin_;
    int hueMax_;
    int morphKernelSize_;
    cv::Mat resultImage_;
};

// 全局便利函数
namespace CircleDetection {
    int quickDetect(const cv::Mat& image, std::vector<CircleInfo>& circles, bool showResult = true);
}

#endif // CIRCLEDETECTOR_H




//#ifndef CIRCLEDETECTOR_H
//#define CIRCLEDETECTOR_H

//#include <opencv2/opencv.hpp>
//#include <opencv2/imgproc.hpp>  // 确保包含imgproc模块（颜色转换依赖）
//#include <vector>
//#include <string>

//// 圆形信息结构体
//struct CircleInfo {
//    cv::Point2f center;       // 圆心
//    float radius;             // 半径
//    double area;              // 轮廓面积
//    double circularity;       // 圆度
//    double areaRatio;         // 轮廓面积/外接圆面积
//    double axisRatio;         // 短轴/长轴（椭圆拟合）
//    std::vector<cv::Point> contour;  // 轮廓

//    // 构造函数
//    CircleInfo(cv::Point2f c, float r, double a, double circ, double ar, double axr, const std::vector<cv::Point>& cnt)
//        : center(c), radius(r), area(a), circularity(circ), areaRatio(ar), axisRatio(axr), contour(cnt) {}
//};

//class CircleDetector {
//private:
//    // LAB颜色空间阈值（成员变量，必须在头文件声明）
//    int lMin_;    // L通道最小值（0-255）
//    int lMax_;    // L通道最大值（0-255）
//    int aMin_;    // A通道最小值（-128-127）
//    int aMax_;    // A通道最大值（-128-127）
//    int bMin_;    // B通道最小值（-128-127）
//    int bMax_;    // B通道最大值（-128-127）
//    int morphKernelSize_;  // 形态学运算核大小
//    cv::Mat resultImage_;  // 结果图像

//public:
//    CircleDetector();  // 构造函数
//    ~CircleDetector(); // 析构函数

//    // 设置LAB阈值（对外接口）
//    void setLABThresholds(int lMin, int lMax, int aMin, int aMax, int bMin, int bMax);
//    // 设置形态学核大小
//    void setMorphologyKernelSize(int kernelSize);
//    // 获取结果图像
//    cv::Mat getResultImage() const;
//    // 保存结果图像
//    bool saveResultImage(const std::string& filename) const;
//    // 核心检测函数
//    int detectCircles(const cv::Mat& image,
//                     std::vector<CircleInfo>& circleResults,
//                     double minArea,
//                     double circularityThresh,
//                     double areaRatioThresh,
//                     double axisRatioMin,
//                     double axisRatioMax,
//                     bool showResults = false);
//    // 简化版检测函数
//    int detectCirclesSimple(const cv::Mat& image, const std::string& windowName = "检测结果");

//private:
//    // LAB颜色过滤（内部实现）
//    cv::Mat labColorFilter(const cv::Mat& image);
//    // 形态学处理（内部实现）
//    cv::Mat morphologyOperation(const cv::Mat& binaryImage);
//    // 计算圆形度量（内部实现）
//    void calculateCircleMetrics(const std::vector<cv::Point>& contour,
//                               double& area,
//                               double& circularity,
//                               double& areaRatio,
//                               double& axisRatio,
//                               cv::Point2f& center,
//                               float& radius);
//    // 绘制检测结果（内部实现）
//    cv::Mat drawResults(const cv::Mat& image, const std::vector<CircleInfo>& circles);
//};

//// 全局快捷检测函数
//namespace CircleDetection {
//    int quickDetect(const cv::Mat& image, std::vector<CircleInfo>& circles, bool showResult = false);
//}

//#endif // CIRCLEDETECTOR_H
