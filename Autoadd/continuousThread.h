// continuousThread.h

#ifndef CONTINUOUS_H
#define CONTINUOUS_H

#include <QThread>
#include "CMvCamera.h" // 根据实际情况引入相机类的头文件
#include <QObject>
#include <QDebug>
#include <QImage>
#include <opencv2/opencv.hpp>
#include <opencv2/tracking.hpp>
#include <opencv2/tracking/feature.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/highgui.hpp>
#include "Zhuizong.h"
class continuousThread : public QThread
{
    Q_OBJECT

public:
    explicit continuousThread(QObject *parent = nullptr, CMvCamera *camera = nullptr);
    ~continuousThread();
    void stopTracking();
    void forceStop();
    void requestStop();
    void stopContinuousReading();    // 停止连续读取图像
    QString receivedata;//延时时间
    QString choicedata="MOSSE";//追踪算法选择



public slots:
    void received(QString data);
    //    void choice(QString data);
    //    void shibienum(int x);
    bool judgenumber();//只是用来判断数字是否符合要求
    void receiveangle1(int a);
protected:
    void run() override;
    bool CheckRisingEdge();



signals:
    void imageReady(Mat *image);
    void threadFinished(); // 新增信号
    void signal_messImage(cv::Mat *image);
    void signal_sendForDetection(cv::Mat *image,Rect2d bbox);
    void signal_cleanlabel();
    void signal_sendForDetection2(cv::Mat *image,Rect2d bbox);
private:
    CMvCamera *m_pcMyCamera;
    bool m_running;
    bool tracking = false;
    std::unique_ptr<Zhuizong> zhuizong;
    //Mat *image=nullptr;
    std::vector<cv::Rect> bboxes;
    cv::Ptr<cv::MultiTracker> multiTracker;
    std::vector<cv::Scalar> colors;
    std::chrono::steady_clock::time_point lastDetectionTime;
    QRect selectionRect1;
    int shibienumber=1;
    bool judge=false;
    bool judgeemit=false;
    bool muban=false;
    int angle2;
    atomic<bool> m_stopRequested{false};// 停止请求标志
    bool isReading = false;          // 是否处于连续读取状态
    std::condition_variable m_cvForGetImage;    // 用于同步等待图像
    std::mutex m_mutex;// 用于同步



};

#endif // CONTINUOUSTHREAD_H
