// CameraThread.cpp

#include "CameraThread.h"
#include <QMessageBox>

/**
 * @brief CameraThread的构造函数
 * @param parent 父对象，用于管理对象的生命周期
 * @param camera CMvCamera对象指针，用于相机操作
 */
CameraThread::CameraThread(QObject *parent, CMvCamera *camera) :
    QThread(parent),
    m_pcMyCamera(camera),
    m_running(true),
    angle2(0)  // 初始化angle2
{
    receivedata="500";
}

CameraThread::~CameraThread()
{
    qDebug() << "CameraThread destructor called";

    // 首先断开所有信号槽连接，防止析构过程中发射信号
    disconnect();

    // 停止线程
    m_running = false;
    m_stopRequested.store(true);

    // 如果线程正在运行，等待其结束
    if (isRunning()) {
        qDebug() << "Waiting for thread to finish...";
        if (!wait(2000)) { // 等待最多2秒
            qDebug() << "Thread did not finish, terminating...";
            terminate();
            wait(); // 等待终止完成
        }
    }

    qDebug() << "CameraThread destructor finished";
}

void CameraThread::run()
{
    qDebug() << "CameraThread::run() started";

    if (!m_pcMyCamera) {
        qDebug() << "Camera pointer is null, exiting thread";
        return;
    }

    cv::Mat image; // 直接使用栈上的 Mat，不用指针

    try {
        m_pcMyCamera->setnonblocking(true);
        qDebug() << "Camera set to non-blocking mode";
    } catch (...) {
        qDebug() << "Failed to initialize camera";
        return;
    }

    while (m_running && !m_stopRequested.load()) {
        try {
            if (m_stopRequested.load() || !m_running) {
                break;
            }

            if (!m_pcMyCamera) {
                break;
            }

            // 获取图像
            image = m_pcMyCamera->timesGetImage();

            if (image.empty()) {
                QThread::msleep(50);
                continue;
            }

            // 图像旋转处理
            cv::Mat processedImage;
            if (angle2 == 1) {
                cv::rotate(image, processedImage, cv::ROTATE_90_CLOCKWISE);
                image = processedImage;
            } else if (angle2 == 2) {
                cv::rotate(image, processedImage, cv::ROTATE_90_COUNTERCLOCKWISE);
                image = processedImage;
            } else if (angle2 == 3) {
                cv::rotate(image, processedImage, cv::ROTATE_180);
                image = processedImage;
            }

            if (m_stopRequested.load() || !m_running) {
                break;
            }

            if (m_pcMyCamera && m_pcMyCamera->isImageReadyForMain()) {
                // 发送清理标签信号
                QMetaObject::invokeMethod(this, [this]() {
                    emit signal_cleanlabel();
                }, Qt::QueuedConnection);

                cv::Rect2d fullImageRoi(0, 0, image.cols, image.rows);

                // 创建深拷贝用于检测
                cv::Mat* imgCopy1 = new cv::Mat(image.clone());
                QMetaObject::invokeMethod(this, [this, imgCopy1, fullImageRoi]() {
                    emit signal_sendForDetection(imgCopy1, fullImageRoi);
                }, Qt::QueuedConnection);
            }

            if (m_stopRequested.load() || !m_running) {
                break;
            }

            // 创建深拷贝用于显示
            cv::Mat* imgCopy2 = new cv::Mat(image.clone());
            QMetaObject::invokeMethod(this, [this, imgCopy2]() {
                emit signal_messImage(imgCopy2);
            }, Qt::QueuedConnection);

        } catch (const std::exception& e) {
            qDebug() << "Exception in camera thread: " << e.what();
            break;
        } catch (...) {
            qDebug() << "Unknown exception in camera thread";
            break;
        }

        // 延时处理
        bool ok;
        int delayMs = receivedata.toInt(&ok);
        if (!ok || delayMs < 0) {
            delayMs = 500;
        }

        int sleepInterval = 50;
        int totalSleep = 0;
        while (totalSleep < delayMs && m_running && !m_stopRequested.load()) {
            QThread::msleep(sleepInterval);
            totalSleep += sleepInterval;
        }
    }

    cv::destroyAllWindows();
    qDebug() << "Camera thread exited normally";
}

bool CameraThread::CheckRisingEdge()
{
    if (!m_pcMyCamera) {
        return false;
    }

    static bool previousState = false;
    bool currentState = false;
    bool inputStatus = false;

    try {
        int nRet = m_pcMyCamera->GetBoolValue("LineStatus", &inputStatus);
        if (nRet != MV_OK) {
            qDebug() << "Failed to get LineStatus. Error code: " << nRet;
            return false;
        }

        currentState = inputStatus;
        bool risingEdgeDetected = (!previousState && currentState);
        previousState = currentState;
        return risingEdgeDetected;

    } catch (...) {
        qDebug() << "Exception in CheckRisingEdge";
        return false;
    }
}

void CameraThread::forceStop()
{
    qDebug() << "CameraThread::forceStop() called";
    requestStop();

    // 等待线程结束，最多等待2秒
    if (!wait(2000)) {
        qDebug() << "Thread did not finish in time, terminating...";
        terminate();  // 强制终止
        wait();       // 等待终止完成
    }
}

void CameraThread::requestStop()
{
    qDebug() << "CameraThread::requestStop() called";
    m_stopRequested.store(true);
    m_running = false;

    // 通知CMvCamera停止阻塞
    if (m_pcMyCamera) {
        try {
            m_pcMyCamera->requestStop();
        } catch (...) {
            qDebug() << "Exception when requesting camera stop";
        }
    }
}

void CameraThread::received(QString data) // 延时
{
    receivedata = data;
    qDebug() << "Received delay setting: " << data;
}

void CameraThread::receiveangle1(int a)
{
    angle2 = a;
    qDebug() << "Received angle setting: " << a;
}
