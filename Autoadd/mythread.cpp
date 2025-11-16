//去除跟踪功能版本
#include "mythread.h"
#include <QMessageBox>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <QDebug>

MyThread::MyThread(QObject *parent)
    : QThread{parent}, myImage(new QImage()),
      cameraPtr(nullptr),
      imagePtr(nullptr),
      angle1(0),
      isProcessing(false)
{
    receivedata="10";
    // 初始化检测时间
    lastDetectionTime = std::chrono::steady_clock::now();
}

MyThread::~MyThread()
{
    delete myImage;
    if (cameraPtr != nullptr)
    {
        delete cameraPtr;
    }
    if (imagePtr != nullptr)
    {
        delete imagePtr;
    }
}

void MyThread::stop()
{
    stopFlag.store(true);
    if(cameraPtr)
    {
        cameraPtr->Close();
        cv::destroyAllWindows();
    }
}

void MyThread::receiveangle(int a)
{
    angle1=a;
    qDebug()<<"jieshouangle"<<angle1;
}

void MyThread::onDetectionFinished()
{
    isProcessing.store(false);
    //qDebug() << "mythread 里面的detect finished";
}

void MyThread::getCameraPtr(CMvCamera *camera)
{
    cameraPtr = camera;
}

void MyThread::getImagePtr(cv::Mat *image)
{
    imagePtr = image;
}

// 线程执行函数，负责相机图像采集、处理和传输
void MyThread::run()
{
    qDebug() << "receivedata =" << receivedata << "ms";

    if (cameraPtr == nullptr || imagePtr == nullptr) {
        return;
    }

    auto lastDisplayTime = std::chrono::steady_clock::now();

    int sleepTime = 1;  // 休眠时间
    int targetDisplayFps = 15;  // 目标显示帧率
    int displayIntervalMs = 1000 / targetDisplayFps;  // 发送到显示画面的间隔

    qDebug() << "msleep =" << sleepTime << "ms, show fps =" << targetDisplayFps << "fps";

    while (cameraPtr && !stopFlag.load())
    {
        auto loopStart = std::chrono::steady_clock::now();

        cameraPtr->CommandExecute("TriggerSoftware");
        *imagePtr = cameraPtr->timesGetImage();

        // 图像旋转
        if (angle1 == 1) {
            cv::Mat rotatedImg;
            cv::rotate(*imagePtr, rotatedImg, cv::ROTATE_90_CLOCKWISE);
            *imagePtr = rotatedImg;
        } else if (angle1 == 2) {
            cv::Mat rotatedImg;
            cv::rotate(*imagePtr, rotatedImg, cv::ROTATE_90_COUNTERCLOCKWISE);
            *imagePtr = rotatedImg;
        } else if (angle1 == 3) {
            cv::Mat rotatedImg;
            cv::rotate(*imagePtr, rotatedImg, cv::ROTATE_180);
            *imagePtr = rotatedImg;
        }

        if (imagePtr->empty()) break;

        auto now = std::chrono::steady_clock::now();
        bool ok;

        // 检测逻辑
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - lastDetectionTime).count()
            >= receivedata.toInt(&ok))
        {
            if (!isProcessing.load())
            {
                isProcessing.store(true);
                emit signal_cleanlabel();

                cv::Mat* imageCopy = new cv::Mat(imagePtr->clone());
                cv::Rect2d detectionArea(0, 0, imageCopy->cols, imageCopy->rows);

                emit signal_sendForDetection(imageCopy, detectionArea);
                lastDetectionTime = now;
            }
            else
            {
                lastDetectionTime = now;
            }
        }

        // 基于时间的显示控制
        auto displayElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastDisplayTime).count();
        if (displayElapsed >= displayIntervalMs)
        {
            cv::Mat* displayCopy = new cv::Mat(imagePtr->clone());
            emit signal_messImage(displayCopy);//显示
            lastDisplayTime = now;
        }

        // 自适应休眠：减去处理耗时
        auto loopEnd = std::chrono::steady_clock::now();
        auto loopTime = std::chrono::duration_cast<std::chrono::milliseconds>(loopEnd - loopStart).count();

        int actualSleep = sleepTime - loopTime;
        if (actualSleep > 0) {
            msleep(actualSleep);
        } else {
            msleep(1);  // 至少休眠1ms，避免CPU空转
        }
    }

    cv::destroyAllWindows();
}

bool MyThread::CheckRisingEdge()
{
    static bool previousState = false;
    bool currentState = false;

    bool inputStatus;
    memset(&inputStatus, 0, sizeof(bool));
    int nRet = cameraPtr->GetBoolValue("LineStatus", &inputStatus);
    if (nRet != MV_OK) {
        qDebug() << "Failed to get Software status. Error code: " << nRet ;
        return false;
    }
    currentState = (inputStatus== 1);
    bool risingEdgeDetected = (!previousState && currentState);
    previousState = currentState;
    return risingEdgeDetected;
}

void MyThread::received(QString data)
{
    receivedata=data;
}


