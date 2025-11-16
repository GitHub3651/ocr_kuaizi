#ifndef CAPSULEDETECTOR_H
#define CAPSULEDETECTOR_H

#include <QObject>
#include <QImage>
#include <opencv2/opencv.hpp>

class CapsuleDetector : public QObject
{
    Q_OBJECT
public:
    explicit CapsuleDetector(QObject *parent = nullptr);
    double minArea;
    int capsulecolor;

signals:
    // 直接发送QImage，避免任何复杂类型
    void imageProcessed(const QImage& img);

public slots:
    int detectMissingCapsule(const cv::Mat& image);
    // 接收 LineEdit 值的槽函数
    void receiveLineEditValue(const QString &value,int color);

private:
    // 辅助转换函数
    QImage matToQImage(const cv::Mat& mat);
};

#endif // CAPSULEDETECTOR_H
