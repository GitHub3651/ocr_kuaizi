  // continuousThread.cpp

#include "continuousThread.h"
#include <QDebug>
#include <opencv2/opencv.hpp>  // 包含 OpenCV 头文件

continuousThread::continuousThread(QObject *parent, CMvCamera *camera) :
    QThread(parent),
    m_pcMyCamera(camera),
    m_running(true),
    isReading(false),
    m_stopRequested(false)
{
    multiTracker = MultiTracker::create();
    receivedata = "500";
}

continuousThread::~continuousThread()
{
    m_running = false;
    wait(); // 等待线程结束
}

void continuousThread::run()
{
    std::unique_ptr<cv::Mat> image = std::make_unique<cv::Mat>();
    vector<cv::Rect2d> boxes(shibienumber + 2); // 存储识别框
    vector<cv::Rect2d> initialBoxes(shibienumber); // 存储初始框位置
    Rect2d firstBox,initialfirstBox,lastbox,initialsecondBox;
    int j = 0;
    bool tracking = false;
    bool boxesSet = false;
    vector<Scalar> colors;
    zhuizong->getRandomColors(colors, shibienumber + 1);
    m_pcMyCamera->setnonblocking(true);

    qDebug() << "get image already";

    while (m_running && !m_stopRequested.load()) {
        if (m_pcMyCamera) {
            *image = m_pcMyCamera->timesGetImage();  // 获取图像
            qDebug() << "get image success";

            if (tracking) {
                // 当正在跟踪时，开始连续读取图像
                while (isReading) {
                    *image = m_pcMyCamera->timesGetImage();  // 获取新的一帧图像
                    qDebug() << "Getting image continuously...";

                    // 跟踪目标并更新框的位置
                    multiTracker->update(*image);
                    Rect2d updatedSecondBox = multiTracker->getObjects()[0];
                    Point2d diff = Point2d(updatedSecondBox.x - lastbox.x, updatedSecondBox.y - lastbox.y);
                    for (int i = 0; i < shibienumber; ++i) {
                        boxes[i].x = initialBoxes[i].x + diff.x;
                        boxes[i].y = initialBoxes[i].y + diff.y;
                    }

                    if (m_pcMyCamera->isImageReadyForMain()) {
                        emit signal_cleanlabel();
                        for (int i = 0; i < shibienumber; ++i) {
                            emit signal_sendForDetection(image.get(), boxes[i]);
                        }
                        qDebug() << "track success";
                    }

                    // 图像处理完成后继续阻塞，等待下次图像到来
                    std::unique_lock<std::mutex> lock(m_mutex);
                    m_cvForGetImage.wait(lock); // 阻塞等待继续读取的信号

                    // 等待图像接收的间隔
                    bool ok;
                    msleep(receivedata.toInt(&ok));  // 延时
                }
            }
            else if (boxesSet) {
                for (int i = 0; i <= j; ++i) {
                    rectangle(*image, boxes[i], colors[i], 4, 1);
                }
                qDebug() << "track wrong";
            }

            qDebug() << "image already send";
            cv::imshow("MultiTracker", *image);  // 显示图像
            emit signal_messImage(image.get()); // 发送图像信号
            qDebug() << "image show";
            char key = (char)cv::waitKey(1);
            if (cv::getWindowProperty("MultiTracker", cv::WND_PROP_AUTOSIZE) < 1) {
                break;
            }
            if (key == 27) {
                m_running = false;
                break;
            }
            else if (key == 's' || key == 'S') {
                if (j < shibienumber) {
                    Rect2d box = selectROI("MultiTracker", *image, true, false);
                    if (box.width > 0 && box.height > 0) {
                        boxes[j] = box;
                        initialBoxes[j] = box;
                        j++;
                        boxesSet = true;
                    }
                }
                else if (j == shibienumber) {
                    Rect2d Box = selectROI("MultiTracker", *image, true, false);
                    if (Box.width > 0 && Box.height > 0) {
                        lastbox = Box;
                        multiTracker->add(cv::TrackerMOSSE::create(), *image, lastbox);
                        j++;
                        tracking = true;
                    }
                    m_pcMyCamera->deferswitchtoblockingafternextframe();
                }
            }
        }
    }

    cv::destroyAllWindows();
}

void continuousThread::stopContinuousReading()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    isReading = false;  // 停止连续读取
    m_stopRequested.store(true); // 停止图像读取
    m_cvForGetImage.notify_all();  // 唤醒线程停止读取
    qDebug() << "Continuous reading stopped.";
}



void continuousThread::forceStop()
{
    qDebug() << "CameraThread::forceStop() called";
    requestStop();

    // 等待线程结束，最多等待1秒
    if (!wait(1000)) {
        qDebug() << "Thread did not finish in time, terminating...";
        terminate();  // 强制终止
        wait();       // 等待终止完成
    }
}

void continuousThread::requestStop()
{
    qDebug() << "CameraThread::requestStop() called";
    m_stopRequested.store(true);
    m_running = false;

    // 通知CMvCamera停止阻塞
    if (m_pcMyCamera) {
        m_pcMyCamera->requestStop();
    }

    // 通知条件变量，唤醒可能在等待的线程
    m_cvForGetImage.notify_all();
}

void continuousThread::stopTracking()
{
    destroyAllWindows();
    selectionRect1 = QRect();
    bboxes.clear();
    multiTracker = cv::MultiTracker::create();
    tracking = false;
    judge = false;
    judgeemit = false;
}

void continuousThread::received(QString data) // 延时
{
    receivedata = data;
}

bool continuousThread::judgenumber()
{
    judge = true;
    return judge;
}

void continuousThread::receiveangle1(int a)
{
    angle2 = a;
}
