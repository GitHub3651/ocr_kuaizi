// CameraThread.h

#ifndef CAMERATHREAD_H
#define CAMERATHREAD_H

#include <QThread>
#include <atomic>
#include <memory>
#include "CMvCamera.h" // 根据实际情况引入相机类的头文件
#include <QObject>
#include <QDebug>
#include <QImage>
#include <opencv2/opencv.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/highgui.hpp>

using namespace cv;

class CameraThread : public QThread
{
    Q_OBJECT

public:
    explicit CameraThread(QObject *parent = nullptr, CMvCamera *camera = nullptr);
    ~CameraThread();
    void forceStop();
    void requestStop();
    QString receivedata; // 延时时间

public slots:
    void received(QString data);
    void receiveangle1(int a);

protected:
    void run() override;
    bool CheckRisingEdge();

signals:
    void imageReady(Mat *image);
    void threadFinished(); // 新增信号
    void signal_messImage(cv::Mat *image);
    void signal_sendForDetection(cv::Mat *image, Rect2d bbox);
    void signal_cleanlabel();

private:
    CMvCamera *m_pcMyCamera;
    std::atomic<bool> m_running;
    std::atomic<bool> m_stopRequested{false};
    int angle2;
};

#endif // CAMERATHREAD_H
