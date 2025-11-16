// 文档1修改后：
#include "CapsuleDetector.h"
#include <QDebug>
#include <QMessageBox>

CapsuleDetector::CapsuleDetector(QObject *parent) : QObject(parent),
    minArea(8000),capsulecolor(0)
{
    // 构造函数实现
}


////925测试版本
//int CapsuleDetector::detectMissingCapsule(const cv::Mat& image)
//{

////    QMessageBox::information(nullptr, "最小面积", QString("minarea: %1").arg(minArea));
//    if (image.empty()) return -1;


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

//    // 应用规则: s > 120 && 20 < h < 70
//    for (int i = 0; i < h.rows; ++i) {
//        for (int j = 0; j < h.cols; ++j) {
//            uchar s_val = s.at<uchar>(i, j);
//            uchar h_val = h.at<uchar>(i, j);

//            if (s_val > 120 && h_val > 20 && h_val < 70) {
//                binaryImage.at<uchar>(i, j) = 255;
//            }
//        }
//    }


////    cv::imshow("hsv二值化结果", binaryImage);
//    // 4. 形态学开运算并显示结果
//    cv::Mat openkernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5,5));
//    cv::Mat closekernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(8,8));
//    cv::Mat opened;
//    cv::morphologyEx(binaryImage, opened, cv::MORPH_OPEN, openkernel);
//    cv::morphologyEx(opened, opened, cv::MORPH_CLOSE, closekernel);

////    cv::namedWindow("开运算结果", cv::WINDOW_NORMAL);
////    cv::imshow("开运算结果", opened);
////    cv::resizeWindow("开运算结果", 600, 400);

//    // 新增：填充黑色空洞
//    cv::Mat filled = opened.clone();  // 复制开运算结果用于填充

//    // 1. 创建一个比原图大2px的掩码，用于floodFill避免边界问题
//    cv::Mat mask = cv::Mat::zeros(filled.rows + 2, filled.cols + 2, CV_8UC1);

//    // 2. 从图像左上角(0,0)点开始填充背景（将背景填充为白色）
//    //    这里假设空洞是黑色(0)，目标区域是白色(255)
//    cv::floodFill(filled, mask, cv::Point(0, 0), 255);

//    // 3. 反转填充结果，得到空洞区域
//    cv::Mat holes = filled == 0;

//    // 4. 将空洞区域填充为白色，与原图合并
//    opened.setTo(255, holes);


//    int count = 0;
//    cv::Mat resultImage = image.clone();

//    // 5. 轮廓检测并显示轮廓
//    std::vector<std::vector<cv::Point>> contours;
//    cv::findContours(opened.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

//    // 创建轮廓显示图像（在开运算结果上绘制轮廓）
//    cv::Mat contourImage = opened.clone();
//    cv::cvtColor(contourImage, contourImage, cv::COLOR_GRAY2BGR); // 转为彩色以便显示彩色轮廓
//    cv::drawContours(contourImage, contours, -1, cv::Scalar(0, 0, 255), 2); // 红色绘制所有轮廓

////    cv::namedWindow("检测到的轮廓", cv::WINDOW_NORMAL);
////    cv::imshow("检测到的轮廓", contourImage);
////    cv::resizeWindow("检测到的轮廓", 600, 400);

//    // 第一步：收集所有符合面积条件的矩形的宽和高
//    std::vector<cv::Rect> validRects;  // 存储符合面积条件的矩形
//    std::vector<int> rectWidths;       // 存储这些矩形的宽度
//    std::vector<int> rectHeights;      // 存储这些矩形的高度


//    for (size_t i = 0; i < contours.size(); i++) {
//        double area = cv::contourArea(contours[i]);
//        if (area > minArea) {
//            cv::Rect rect = cv::boundingRect(contours[i]);
//            validRects.push_back(rect);
//            rectWidths.push_back(rect.width);
//            rectHeights.push_back(rect.height);
//        }
//    }

//    // 第二步：计算宽和高的平均值（避免除以零）
//    if (validRects.empty()) {
//        // 没有符合条件的矩形，直接返回
//        // 显示红色NG
//        cv::putText(resultImage, "NG",
//                    cv::Point(100, 100),  // 位置
//                    cv::FONT_HERSHEY_SIMPLEX, 5,  // 字体和大小
//                    cv::Scalar(0, 0, 255),  // 红色
//                    5);  // 线宽
//         return 0;  // 提前返回，避免后续除零
//    }

//    // 计算宽度平均值
//    int widthSum = 0;
//    for (int w : rectWidths) widthSum += w;
//    double avgWidth = static_cast<double>(widthSum) / rectWidths.size();

//    // 计算高度平均值
//    int heightSum = 0;
//    for (int h : rectHeights) heightSum += h;
//    double avgHeight = static_cast<double>(heightSum) / rectHeights.size();

//    // 设定筛选阈值（下限和上限）
//    double sizeLowerThresholdRatio = 0.5;  // 下限比例（低于平均值的60%视为过小）

//    // 计算宽高的上下限
//    int minValidWidth = static_cast<int>(avgWidth * sizeLowerThresholdRatio);

//    int minValidHeight = static_cast<int>(avgHeight * sizeLowerThresholdRatio);


//    // 重新筛选矩形，保留宽和高在[下限, 上限]范围内的
//    for (const cv::Rect& rect : validRects) {
//        // 同时检查宽和高是否在有效范围内
//        bool widthValid = (rect.width >= minValidWidth)/* && (rect.width <= maxValidWidth)*/;
//        bool heightValid = (rect.height >= minValidHeight) /*&& (rect.height <= maxValidHeight)*/;

//        if (widthValid && heightValid) {
//            cv::rectangle(resultImage, rect, cv::Scalar(0, 255, 0), 4);
//            count++;
//   }
//    }

////    // 添加OK/NG显示功能
////    if ((count % 10 == 0)&& (count!=0)) {
////        // 显示绿色OK
////        cv::putText(resultImage, "OK",
////                    cv::Point(100, 100),  // 位置
////                    cv::FONT_HERSHEY_SIMPLEX, 5,  // 字体和大小
////                    cv::Scalar(0, 255, 0),  // 绿色
////                    5);  // 线宽
////    } else {
////        // 显示红色NG
////        cv::putText(resultImage, "NG",
////                    cv::Point(100, 100),  // 位置
////                    cv::FONT_HERSHEY_SIMPLEX, 5,  // 字体和大小
////                    cv::Scalar(0, 0, 255),  // 红色
////                    5);  // 线宽
////    }

////    cv::namedWindow("结果", cv::WINDOW_NORMAL);
////    cv::imshow("结果", resultImage);
////    cv::resizeWindow("结果", 600, 400);

//    return count;
//}

//10.14版本
//int CapsuleDetector::detectMissingCapsule(const cv::Mat& image)
//{
//    if (image.empty()) return -1;

//    // 1. 转换为HSV色彩空间
//    cv::Mat hsvImage;
//    cv::cvtColor(image, hsvImage, cv::COLOR_BGR2HSV);

//    // 2. 分离HSV通道
//    std::vector<cv::Mat> hsvChannels;
//    cv::split(hsvImage, hsvChannels);
//    cv::Mat h = hsvChannels[0]; // 色调 (0-180)
//    cv::Mat s = hsvChannels[1]; // 饱和度 (0-255)
//    cv::Mat v = hsvChannels[2]; // 明度 (0-255)

//    // 3. 基于饱和度的自适应阈值分割
//    // 策略：有色胶囊通常具有较高饱和度，背景饱和度较低
//    cv::Mat binaryImage;

//    // 方法1：固定饱和度阈值（适用于背景为灰白色的情况）
//    int saturationThreshold = 80;  // 可根据实际情况调整（30-80之间）
//    cv::threshold(s, binaryImage, saturationThreshold, 255, cv::THRESH_BINARY);

//    // 方法2（可选）：自适应阈值（如果光照不均匀）
//    // cv::adaptiveThreshold(s, binaryImage, 255,
//    //                       cv::ADAPTIVE_THRESH_GAUSSIAN_C,
//    //                       cv::THRESH_BINARY, 51, -10);

//    // 方法3（可选）：Otsu自动阈值
//    // cv::threshold(s, binaryImage, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

//    // 4. 可选：结合亮度信息过滤过暗或过亮区域
//    cv::Mat brightnessMask;
//    cv::inRange(v, 30, 250, brightnessMask);  // 排除过暗和过亮的区域
//    cv::bitwise_and(binaryImage, brightnessMask, binaryImage);

//    cv::namedWindow("饱和度二值化结果", cv::WINDOW_NORMAL);
//    cv::imshow("饱和度二值化结果", binaryImage);
//    cv::resizeWindow("饱和度二值化结果", 600, 400);

//    // 5. 形态学处理：去除噪声
//    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
//    cv::Mat opened;
//    cv::morphologyEx(binaryImage, opened, cv::MORPH_OPEN, kernel);

////    // 可选：进行闭运算填充胶囊内部的小孔
////    cv::Mat closed;
////    cv::morphologyEx(opened, closed, cv::MORPH_CLOSE, kernel);

//    cv::namedWindow("形态学处理结果", cv::WINDOW_NORMAL);
//    cv::imshow("形态学处理结果", opened);
//    cv::resizeWindow("形态学处理结果", 600, 400);
//    int count = 0;
//    cv::Mat resultImage = image.clone();

//    // 5. 轮廓检测并显示轮廓
//    std::vector<std::vector<cv::Point>> contours;
//    cv::findContours(opened.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

//    // 创建轮廓显示图像（在开运算结果上绘制轮廓）
//    cv::Mat contourImage = opened.clone();
//    cv::cvtColor(contourImage, contourImage, cv::COLOR_GRAY2BGR); // 转为彩色以便显示彩色轮廓
//    cv::drawContours(contourImage, contours, -1, cv::Scalar(0, 0, 255), 2); // 红色绘制所有轮廓
//    cv::namedWindow("检测到的轮廓", cv::WINDOW_NORMAL);
//    cv::imshow("检测到的轮廓", contourImage);
//    cv::resizeWindow("检测到的轮廓", 600, 400);

//    // 第一步：收集所有符合面积条件的矩形的宽和高
//    std::vector<cv::Rect> validRects;  // 存储符合面积条件的矩形
//    std::vector<int> rectWidths;       // 存储这些矩形的宽度
//    std::vector<int> rectHeights;      // 存储这些矩形的高度

//    for (size_t i = 0; i < contours.size(); i++) {
//        double area = cv::contourArea(contours[i]);
//        if (area > 5000 ) {
//            cv::Rect rect = cv::boundingRect(contours[i]);
//            validRects.push_back(rect);
//            rectWidths.push_back(rect.width);
//            rectHeights.push_back(rect.height);
//        }
//    }

//    // 第二步：计算宽和高的平均值（避免除以零）
//    if (validRects.empty()) {
//        // 没有符合条件的矩形，直接返回
//        // 显示红色NG
//        cv::putText(resultImage, "NG",
//                    cv::Point(100, 100),  // 位置
//                    cv::FONT_HERSHEY_SIMPLEX, 5,  // 字体和大小
//                    cv::Scalar(0, 0, 255),  // 红色
//                    5);  // 线宽
//        QImage img = matToQImage(resultImage);
////        if (!img.isNull()) emit imageProcessed(img);
//    }

//    // 计算宽度平均值
//    int widthSum = 0;
//    for (int w : rectWidths) widthSum += w;
//    double avgWidth = static_cast<double>(widthSum) / rectWidths.size();

//    // 计算高度平均值
//    int heightSum = 0;
//    for (int h : rectHeights) heightSum += h;
//    double avgHeight = static_cast<double>(heightSum) / rectHeights.size();

//    // 设定筛选阈值（下限和上限）
//    double sizeLowerThresholdRatio = 0.3;  // 下限比例（低于平均值的60%视为过小）
//    double sizeUpperThresholdRatio = 2;  // 上限比例（高于平均值的140%视为过大）

//    // 计算宽高的上下限
//    int minValidWidth = static_cast<int>(avgWidth * sizeLowerThresholdRatio);
//    int maxValidWidth = static_cast<int>(avgWidth * sizeUpperThresholdRatio);
//    int minValidHeight = static_cast<int>(avgHeight * sizeLowerThresholdRatio);
//    int maxValidHeight = static_cast<int>(avgHeight * sizeUpperThresholdRatio);

//    // 重新筛选矩形，保留宽和高在[下限, 上限]范围内的
//    for (const cv::Rect& rect : validRects) {
//        // 同时检查宽和高是否在有效范围内
//        bool widthValid = (rect.width >= minValidWidth) && (rect.width <= maxValidWidth);
//        bool heightValid = (rect.height >= minValidHeight) && (rect.height <= maxValidHeight);

//        if (widthValid && heightValid) {
//            cv::rectangle(resultImage, rect, cv::Scalar(0, 255, 0), 4);
//            count++;
//        }
//    }

////    // 添加OK/NG显示功能
////    if ((count % 10 == 0)&& (count!=0)) {
////        // 显示绿色OK
////        cv::putText(resultImage, "OK",
////                    cv::Point(100, 100),  // 位置
////                    cv::FONT_HERSHEY_SIMPLEX, 5,  // 字体和大小
////                    cv::Scalar(0, 255, 0),  // 绿色
////                    5);  // 线宽
////    } else {
////        // 显示红色NG
////        cv::putText(resultImage, "NG",
////                    cv::Point(100, 100),  // 位置
////                    cv::FONT_HERSHEY_SIMPLEX, 5,  // 字体和大小
////                    cv::Scalar(0, 0, 255),  // 红色
////                    5);  // 线宽
////    }

////    // 发送处理后的图像
////    QImage img = matToQImage(resultImage);
////    if (!img.isNull()) {
////        emit imageProcessed(img);
////    }

//    return count;
//}




//10.17版本
int CapsuleDetector::detectMissingCapsule(const cv::Mat& image)
{
    //面积自适应
    if (image.empty()) return -1;

    cv::Mat hsvImage;
    cv::cvtColor(image, hsvImage, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> hsvChannels;
    cv::split(hsvImage, hsvChannels);
    cv::Mat h = hsvChannels[0], s = hsvChannels[1], v = hsvChannels[2];  // 后续直接使用

//    // ============ 仅保留：饱和度标准差计算 ============
//    cv::Scalar mean, stddev;
//    cv::meanStdDev(s, mean, stddev);
//    double satStdDev = stddev[0]; // 唯一判断依据：饱和度标准差


//        // 输出简化后的判断依据（仅含饱和度标准差）
//        qDebug() << "satStdDev" << satStdDev;
//        // 单一阈值判断（阈值25参考原代码，可根据实际数据调整）
//        bool isWhiteTablet = (satStdDev < 100);
        int count = 0;
        if (capsulecolor==1)
    {
        // 1. 转换为灰度图
        cv::Mat grayImage;
        cv::cvtColor(image, grayImage, cv::COLOR_BGR2GRAY);

        // 2. 使用高斯模糊减少噪声
        cv::Mat blurred;
        cv::GaussianBlur(grayImage, blurred, cv::Size(5, 5), 0);

        // 3. 使用自适应阈值或Otsu阈值检测白色区域
        cv::Mat binaryImage;

        // 方法1: Otsu自动阈值(适合光照均匀的情况)
        cv::threshold(blurred, binaryImage, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        //        cv::namedWindow("二值化结果", cv::WINDOW_NORMAL);
        //        cv::imshow("二值化结果", binaryImage);
        //        cv::resizeWindow("二值化结果", 600, 400);

        // 4. 形态学处理:先闭运算填充药品内部的小孔,再开运算去除小噪声
//        cv::Mat kernel1 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cv::Mat morphed;
//        cv::morphologyEx(binaryImage, morphed, cv::MORPH_CLOSE, kernel1);

        cv::Mat kernel2 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(11, 11));
        cv::morphologyEx(binaryImage, morphed, cv::MORPH_OPEN, kernel2);       // 开运算去噪声

        //        cv::namedWindow("形态学处理结果", cv::WINDOW_NORMAL);
        //        cv::imshow("形态学处理结果", morphed);
        //        cv::resizeWindow("形态学处理结果", 600, 400);


        // 5. 轮廓检测
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(morphed.clone(), contours, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

        // 创建轮廓显示图像
        cv::Mat contourImage = morphed.clone();
        cv::cvtColor(contourImage, contourImage, cv::COLOR_GRAY2BGR);
        cv::drawContours(contourImage, contours, -1, cv::Scalar(0, 0, 255), 2);
        cv::namedWindow("检测到的轮廓", cv::WINDOW_NORMAL);
        cv::imshow("检测到的轮廓", contourImage);
        cv::resizeWindow("检测到的轮廓", 600, 400);

        // 第一步：收集所有符合面积条件的矩形的宽和高
        std::vector<cv::Rect> validRects;  // 存储符合面积条件的矩形
        std::vector<int> rectWidths;       // 存储这些矩形的宽度
        std::vector<int> rectHeights;      // 存储这些矩形的高度

        for (size_t i = 0; i < contours.size(); i++) {
            double area = cv::contourArea(contours[i]);
            if (area > 5000 && area < 50000  ) {
                cv::Rect rect = cv::boundingRect(contours[i]);
                validRects.push_back(rect);
                rectWidths.push_back(rect.width);
                rectHeights.push_back(rect.height);
            }
        }

        // 第二步：计算宽和高的平均值（避免除以零）
        if (validRects.empty()) {
//            // 没有符合条件的矩形，直接返回
//            // 显示红色NG
//            cv::putText(resultImage, "NG",
//                        cv::Point(100, 100),  // 位置
//                        cv::FONT_HERSHEY_SIMPLEX, 5,  // 字体和大小
//                        cv::Scalar(0, 0, 255),  // 红色
//                        5);  // 线宽
//            QImage img = matToQImage(resultImage);
//            if (!img.isNull()) emit imageProcessed(img);
            return 0;
        }

        // 计算宽度平均值
        int widthSum = 0;
        for (int w : rectWidths) widthSum += w;
        double avgWidth = static_cast<double>(widthSum) / rectWidths.size();

        // 计算高度平均值
        int heightSum = 0;
        for (int h : rectHeights) heightSum += h;
        double avgHeight = static_cast<double>(heightSum) / rectHeights.size();

        // 设定筛选阈值（下限和上限）
        double sizeLowerThresholdRatio = 0.6;  // 下限比例（低于平均值的60%视为过小）
        double sizeUpperThresholdRatio = 1.3;  // 上限比例（高于平均值的140%视为过大）

        // 计算宽高的上下限
        int minValidWidth = static_cast<int>(avgWidth * sizeLowerThresholdRatio);
        int maxValidWidth = static_cast<int>(avgWidth * sizeUpperThresholdRatio);
        int minValidHeight = static_cast<int>(avgHeight * sizeLowerThresholdRatio);
        int maxValidHeight = static_cast<int>(avgHeight * sizeUpperThresholdRatio);

        // 重新筛选矩形，保留宽和高在[下限, 上限]范围内的
        for (const cv::Rect& rect : validRects) {
            // 同时检查宽和高是否在有效范围内
            bool widthValid = (rect.width >= minValidWidth) && (rect.width <= maxValidWidth);
            bool heightValid = (rect.height >= minValidHeight) && (rect.height <= maxValidHeight);

            if (widthValid && heightValid) {
//                cv::rectangle(resultImage, rect, cv::Scalar(0, 255, 0), 4);
                count++;
            }
        }
    }
    // --------------- 分支2：彩色胶囊检测 ---------------
    else
    {
        // 2. 基于饱和度的Otsu阈值分割
        cv::Mat binaryImage;
        cv::threshold(s, binaryImage, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        // 3. 结合亮度信息过滤
        cv::Mat brightnessMask;
        cv::inRange(v, 30, 250, brightnessMask);
        cv::bitwise_and(binaryImage, brightnessMask, binaryImage);

        // 4. 形态学处理
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cv::Mat opened;
         cv::morphologyEx(binaryImage, opened, cv::MORPH_OPEN, kernel);

        // 5. 轮廓检测
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(opened.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        // 创建轮廓显示图像
        cv::Mat contourImage = opened.clone();
        cv::cvtColor(contourImage, contourImage, cv::COLOR_GRAY2BGR);
        cv::drawContours(contourImage, contours, -1, cv::Scalar(0, 0, 255), 2);

        cv::namedWindow("检测到的轮廓", cv::WINDOW_NORMAL);
        cv::imshow("检测到的轮廓", contourImage);
        cv::resizeWindow("检测到的轮廓", 600, 400);

        // ========== 自适应面积阈值：收集所有轮廓面积 ==========
        std::vector<double> allAreas;
        for (size_t i = 0; i < contours.size(); i++) {
            double area = cv::contourArea(contours[i]);
            if (area > 1000) { // 过滤极小噪声（面积<50的视为噪声，可根据实际调整）
                allAreas.push_back(area);
            }
        }

        if (allAreas.empty()) { // 无有效轮廓，判定为NG
            return 0;
        }

        // 计算所有有效轮廓面积的平均值（核心修改：替换百分位为平均值）
        double areaSum = 0.0;
        for (double area : allAreas) {
            areaSum += area; // 累加所有有效面积
        }
        double areaMean = areaSum / allAreas.size(); // 平均值 = 总面积 / 有效轮廓数量


        // 动态阈值：只设下限，不设上限（或设一个很大的上限）
        double minAreaThreshold = areaMean * 0.5;  // 参考面积的50%
        qDebug()<< " minareathreshold:" << minAreaThreshold;

        // 收集符合面积条件的矩形
        std::vector<cv::Rect> validRects;
        std::vector<int> rectWidths;
        std::vector<int> rectHeights;

        for (size_t i = 0; i < contours.size(); i++) {
            double area = cv::contourArea(contours[i]);
            if (area > minAreaThreshold) {
                cv::Rect rect = cv::boundingRect(contours[i]);
                validRects.push_back(rect);
                rectWidths.push_back(rect.width);
                rectHeights.push_back(rect.height);
            }
        }

        // 无有效矩形时显示NG
        if (validRects.empty()) {
//            cv::putText(resultImage, "NG",
//                        cv::Point(100, 100),
//                        cv::FONT_HERSHEY_SIMPLEX, 5,
//                        cv::Scalar(0, 0, 255),
//                        5);
//            QImage img = matToQImage(resultImage);
//            if (!img.isNull()) emit imageProcessed(img);
            return 0;
        }

        // 计算宽高平均值
        int widthSum = 0;
        for (int w : rectWidths) widthSum += w;
        double avgWidth = static_cast<double>(widthSum) / rectWidths.size();
        int heightSum = 0;
        for (int h : rectHeights) heightSum += h;
        double avgHeight = static_cast<double>(heightSum) / rectHeights.size();

        // 设定筛选阈值并筛选矩形
        double sizeLowerThresholdRatio = 0.2;
        double sizeUpperThresholdRatio = 2;
        int minValidWidth = static_cast<int>(avgWidth * sizeLowerThresholdRatio);
        int maxValidWidth = static_cast<int>(avgWidth * sizeUpperThresholdRatio);
        int minValidHeight = static_cast<int>(avgHeight * sizeLowerThresholdRatio);
        int maxValidHeight = static_cast<int>(avgHeight * sizeUpperThresholdRatio);

        for (const cv::Rect& rect : validRects) {
            bool widthValid = (rect.width >= minValidWidth) && (rect.width <= maxValidWidth);
            bool heightValid = (rect.height >= minValidHeight) && (rect.height <= maxValidHeight);
            if (widthValid && heightValid) {
//                cv::rectangle(resultImage, rect, cv::Scalar(0, 255, 0), 4);
                count++;
            }
        }
    }

    // --------------- 统一：发送结果图像 + 返回胶囊数量 ---------------
    return count;
}


// 核心转换函数（确保稳定）
QImage CapsuleDetector::matToQImage(const cv::Mat& mat)
{
    if (mat.empty()) return QImage();

    // 只处理最常见的两种格式
    if (mat.type() == CV_8UC3) {
        // BGR -> RGB
        cv::Mat rgbMat;
        cv::cvtColor(mat, rgbMat, cv::COLOR_BGR2RGB);
        return QImage(rgbMat.data,
                     rgbMat.cols,
                     rgbMat.rows,
                     rgbMat.step,
                     QImage::Format_RGB888).copy(); // 必须复制
    }
    else if (mat.type() == CV_8UC1) {
        // 灰度图
        return QImage(mat.data,
                     mat.cols,
                     mat.rows,
                     mat.step,
                     QImage::Format_Grayscale8).copy();
    }
    return QImage();
}

void CapsuleDetector::receiveLineEditValue(const QString &value,int color)
{
    bool ok;
    minArea=value.toDouble(&ok);
    capsulecolor=color;
//    QMessageBox::information(nullptr, "minarea", QString("minarea: %1").arg(minArea));
}

