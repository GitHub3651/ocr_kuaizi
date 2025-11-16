#ifndef MYTHREAD_H
#define MYTHREAD_H

#include <QThread>
#include <QImage>
#include <QMutexLocker>
#include <opencv2/opencv.hpp>
#include <opencv2/tracking.hpp>
#include <opencv2/tracking/feature.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/highgui.hpp>
#include "cmvcamera.h"
#include "Zhuizong.h"

class MyThread : public QThread
{
    Q_OBJECT

public:
    MyThread(QObject *parent = nullptr);
    ~MyThread();
    void stop();
    void getCameraPtr(CMvCamera *camera);
    void getImagePtr(cv::Mat *image);
    void run() override;
    void startTracking();
//    void stopTracking();
    bool CheckRisingEdge();
    QString receivedata;
    QString choicedata="MOSSE";
    int shibienumber=1;

private:
    CMvCamera *cameraPtr = nullptr;
    cv::Mat *imagePtr = nullptr;
    QImage *myImage = nullptr;
    bool tracking = false;
    Zhuizong *zhuizong;
    bool judge=false;
    bool judgeemit=false;
    std::vector<cv::Rect> bboxes;
    std::vector<cv::Rect> abboxes;
    cv::Ptr<cv::MultiTracker> multiTracker;
    std::vector<cv::Scalar> colors;
    std::chrono::steady_clock::time_point lastDetectionTime;
    QRect selectionRect1;
    int angle1=0;
    std::atomic<bool> isProcessing;  // 是否正在处理
    std::atomic<bool> stopFlag{false}; //停止标志


signals:
    //void signal_messImage(const QImage &image);
    void signal_messImage(cv::Mat *image);
    void signal_sendForDetection(cv::Mat *image,Rect2d bbox);
    void signal_sendForDetection2(cv::Mat *image,Rect2d bbox);
    void signal_cleanlabel();

public slots:
    //void handleKeyPress(int key);
    void received(QString data);
//    void choice(QString data);
//    void shibienum(int x);
//    bool judgenumber();//只是用来判断
    void receiveangle(int a);
    void onDetectionFinished(); // 检测完成回调

};

#endif // MYTHREAD_H
