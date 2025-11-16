#ifndef WIDGET_H
#define WIDGET_H

#ifndef GLOG_NO_ABBREVIATED_SEVERITIES
#define GLOG_NO_ABBREVIATED_SEVERITIES
#define GOOGLE_GLOG_DLL_DECL
#endif

#include <QWidget>
#include "omp.h"
#include "opencv2/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include <chrono>
#include <iomanip>
#include <vector>
#include <QMetaType>
#include <QTranslator>
#include <QSettings>
#include <QStandardItemModel>
#include "waitting.h"
#include <string>
#include <QSqlDatabase>
#include "databasesetting.h"
#include "enlarge.h"
#include "choosebarcodedialog.h"
#include <windows.h>
#include <dbt.h>
#include <QProcess>
#include <QFileSystemWatcher>
#include <QTextCodec>
#include <QImageReader>
#include <cstring>
#include <numeric>
#include <QImage>
#include <QThread>
#include <QtWidgets/QMainWindow>
#include "MvErrorDefine.h"
#include "CameraParams.h"
#include "MvCameraControl.h"
#include "cmvcamera.h"
#include "mythread.h"
#include "CameraThread.h"
#include "snap7.h"
#include "PaddleOCR/include/config.h"
#include <PaddleOCR/include/ocr_det.h>
#include <PaddleOCR/include/ocr_rec.h>
#include <QImage>
#include "imagelabel.h"
#include "Zhuizong.h"
#include <opencv2/opencv.hpp>
#include <opencv2/tracking.hpp>
#include <opencv2/tracking/feature.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/highgui.hpp>
#include <QGraphicsScene>
#include <QCloseEvent>
#include <algorithm>
#include <cctype>
#include <regex>
#include <utility> // for std::pair
#include <queue>
#include <mutex>
#include <templatematch.h>
#include "circledetector.h"
#include "CapsuleDetector.h"
#include "cutlerydetector.h"

using namespace cv;
using namespace PaddleOCR;

namespace Ui {
class Widget;
}

class Widget : public QWidget
{
    Q_OBJECT

public:
    explicit Widget(QWidget *parent = nullptr);
    ~Widget();

    std::string qstr2str(const QString qstr);
    QString str2qstr(const std::string str)
    {
        return QString::fromUtf8(str.data());
        //return QString::fromLocal8Bit(str.data());
    }


    OCRConfig *config = nullptr;
    DBDetector *det = nullptr;
    Classifier *cls = nullptr;
    CRNNRecognizer *rec = nullptr;
    int nRet = -1;
    void* m_handle = NULL;
    void initWidget();
    void saveImage(QString format,QString savePath);
    void saveImage2(QString format,QString savePath);
    void display(const Mat* image);

signals:
    void captureFrame(Mat image);
    void sendDataTo(QString);
    //    void choiceto(QString);
    //    void shibienum(int);
    void judgenumber();
    void pipei();
    void imgmuban(Mat*img);
    void imgshibie(Mat *img);
    void kernal(int n);
    void jiancestring(String targetstring1);
    void caijianchicun(int width_min,int width_max,int height_min,int height_max,int block_size1,int fixedcols,int fixedrows,int horizontalKernel,int verticalKernel);
    void ssim(int s);
    void rotate(int angle);
    // 声明发送 LineEdit 值的信号（参数为输入的文本）
    void sendLineEditValue(const QString &value,int color);
    void detectionFinished();//检测完了发信号回去，避免冲突


private slots:
    void showscreen();

    void slot_display();

    void slot_displayImage(QImage myImage);

    void slot_displayAndDetect(cv::Mat *image);

    //    void slot_readAndDetect(cv::Mat *image,Rect2d bbox);

    //    void slot_readAndDetect3(cv::Mat *image,Rect2d bbox);

    //    void slot_readAndDetect2(cv::Mat *image,Rect2d diffbox);

    void slot_readAndDetect7(cv::Mat *image, Rect2d diffbox);

    void slot_readAndDetect6(cv::Mat *image, Rect2d diffbox);

    void slot_readAndDetect5(cv::Mat *image, Rect2d diffbox);

    void slot_readAndDetect4(cv::Mat *image,Rect2d diffbox);

    void on_VideoShoot_clicked();

    void on_ReShoot_clicked();

    void on_HandwareDetect_clicked();

    void on_CloseCamera_clicked();

    void onSpinBoxValueChanged(int value);

    void on_sureButton_clicked();

    void on_Saveimage_clicked();

    void onImageReady(Mat *image);

    void onThreadFinished();

    void on_plcbtn_clicked();

    void on_ConnectpushButton_clicked();

    void on_DisconnectpushButton_clicked();

    void on_WriteVDpushButton_clicked();

    void on_WriteVDpushButton_2_clicked();

    void rightremove();

    void wrongremove();

    void on_WriteVDpushButton_3_clicked();

    //    void on_cut_cancelButton_clicked();

    void on_textsure_btn_clicked();

    //    void rightmove_io();

    //    void wrongmove_io();

    QImage cvMatToQImage(const cv::Mat& mat);

    Mat* QImageToMat(const QImage &image);

    void on_cancel_clicked();

    void on_delayButton_clicked();

    //    void on_comboBox_2_currentTextChanged(const QString &arg1);

    //    void on_pushButton_clicked();

    void slot_clearResultLabel();

    void closeEvent(QCloseEvent *event) override;

    void on_judge_clicked();

    bool isDigitNumber(const std::string& str);

    bool isChineseChar(unsigned char c);

    bool isAlnumOrChinese(char c);

    void on_plcmodebtn_clicked();

    void on_eliminatebutton_clicked();

    //    void on_pushButton_muban_clicked();

    static void drawRectangle(int event, int x, int y,int flags, void* param);

    Mat drawRoi(Mat img);

    //    void on_judge_triggered(QAction *arg1);

    //    void on_Local_image_clicked();


    void on_pushButton_3_clicked();


    void on_pushButton_5_clicked();

    void on_pushButton_4_clicked();

    void on_pushButton_6_clicked();

    void on_pushButton_7_clicked();

    void on_pushButton_8_clicked();

    void on_cut_cancelButton_2_clicked();

    void on_cut_cancelButton_3_clicked();



    void on_pushButton_9_clicked();

    void on_pushButton_clicked();

private:

    Ui::Widget *ui;
    QTimer *timer;
    int imageIndex;
    QString imagePath;
    QStringList imageFiles;
    bool recognitionCompletedFlag;
    int ngImages;     // NG（识别错误）图像数量
    int old_m_x1=0,old_m_x2=0,old_m_y1=0,old_m_y2=0;
    int a1,a2,b1,b2;
    int m_x1,m_x2,m_y1,m_y2;//识别框的四个坐标
    //    Waitting wa;
    QTimer *m_timer;
    QTimer *timer1;
    bool isCollecting;
    bool m_bOpenDevice;
    MV_CC_DEVICE_INFO_LIST m_stDevList;
    CMvCamera *m_pcMyCamera = NULL;
    MyThread *myThread = NULL;
    Mat *myImage = NULL;
    Mat *processedImage = NULL;
    Mat *rotatedImage = NULL;
    Mat *muban;
    QString datatime; //用于保存用户输入的日期
    int exposureValue; // 用于保存曝光值
    CameraThread *cameraThread=NULL;
    QImage *QmyImage=NULL;
    TS7Client* client;
    char *Address;
    int Rack = 0;
    int Slot = 1;
    int color=1;
    QMap<QString, bool> settings;
    QPointer<ImageLabel> imageLabel;
    cv::Mat croppedImage;
    bool isDrawingEnabled=false;  // 判断是否画框
    cv::Mat affineMatrix; // 仿射矩阵
    QRect redRect;
    QRect blueRect;
    cv::Mat img1;
    cv::Mat img2;
    cv::Mat *frame;
    cv::Rect roi;
    Mat roi1;
    Mat roi2;
    double xRatio;
    double yRatio;
    bool first;
    int x=1;//识别框数量
    vector<vector<QRect>> allDetectedRects;
    std::vector<QRect> detectedRects;
    QRect dingweiRect;
    QRect selectionRect;
    QRect selectionRect1;
    String allResults;
    QVector<std::string> string1;
    int j=1;//用于统计识别次数
    int k=1;
    bool tracking;
    bool judge=false;
    Zhuizong *zhuizong;
    TemplateMatch*  templatematch;
    cv::Rect trackWindow;
    vector<Scalar> colors;
    QVector<QPolygonF> newGreenPolygons;
    QVector<QPolygonF> newbluePolygons;
    QVector<QPolygonF> newredPolygons;
    cv::Ptr<cv::MultiTracker> multiTracker;
    std::chrono::steady_clock::time_point lastDetectionTime;
    int mode;
    QString path;
    int wrongindex=0;
    std::queue<std::pair<int, int>> removalQueue;
    int PLCmode;
    int totalImages;  // 总图像数量
    //    double totalTime;  //总耗时
    int currentImagesSnapshot;
    vector<Mat> digitTemplates;
    cv::Mat templateImg;
    vector<Mat> digitRegions;
    bool savefirst;
    QString selectedDir;
    int angle=0;

    void loadSettings();

    void saveSettings();

    void setupDefaultValues();

    CapsuleDetector capsuleDetector;  // 添加CapsuleDetector成员变量
    CutleryDetector detector;  // 筷子勺子检测器实例

    // 视频录制相关
    bool isRecording;
    cv::VideoWriter videoWriter;
    QString videoFilePath;

    // 异步帧队列
    std::queue<cv::Mat> frameQueue;
    std::mutex queueMutex;
    QThread* videoThread;
    bool videoThreadRunning;


};

#endif // WIDGET_H
