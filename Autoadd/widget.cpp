#include "widget.h"
#include "ui_widget.h"
#include "SerialPort.h"
#include "waitting.h"
#include "databasesetting.h"
#include "enlarge.h"
#include "choosebarcodedialog.h"
#include <QTimer>
#include <QThread>
#include <QFileDialog>
#include <QImageReader>
#include <QLabel>
#include <QPainter>
#include <QLineEdit>
#include <QMetaType>
#include <QStandardItemModel>
#include <QHeaderView>
#include <QDebug>
#include <QFileDialog>
#include <QFile>
#include <QString>
#include <QPixmap>
#include <QMessageBox>
#include <QDesktopServices>
#include <QDateTime>
#include <QApplication>
#include <QTranslator>
#include <QIcon>
#include <QtSerialPort/QtSerialPort>
#include <QCamera>
#include <QCameraInfo>
#include <QDesktopWidget>
#include <QSettings>
#include <QSplashScreen>
#include <QTextCodec>
#include <QtSql/QSqlError>
#include <QtSql/QSqlQuery>
#include <QVariantList>
#include <QtSql/QSqlDatabase>
#include <windows.h>
#include <iostream>
#include <memory>
#include "snap7.h"
#include <QElapsedTimer>
#include <queue>
#include <utility> // for std::pair
#include <QFile>
#include <QSettings>

#pragma execution_character_set("utf-8")
using namespace std;
cv::Point pt1, pt2;
Widget::Widget(QWidget *parent)
    : QWidget(parent),
      ui(new Ui::Widget),
      timer(new QTimer(this)),
      timer1(new QTimer(this)),
      imageIndex(0),
      color(1),
      templatematch(nullptr),
      tracking(true),
      zhuizong(nullptr),
      first(false),
      savefirst(false),
      imageLabel(new ImageLabel(this)),
      capsuleDetector(this) // 初始化capsuleDetector
{

    ui->setupUi(this);

    // UI文件中已经直接使用ImageLabel，不需要运行时替换
    imageLabel = ui->image_undetected;
    qRegisterMetaType<cv::Mat>("cv::Mat");
    qRegisterMetaType<cv::Mat *>("cv::Mat*");
    qRegisterMetaType<Rect2d>("Rect2d");
    qRegisterMetaType<QString>("QString");
    // 设置默认打开的标签页
    //     QTabWidget *tabWidget = new QTabWidget(this);
    //     tabWidget->setCurrentIndex(0);
    // 这里上面都不是qt官方的格式，一定要注册否则连接不上。
    // zhuizong=new Zhuizong;
    unique_ptr<Zhuizong> zhuizong = make_unique<Zhuizong>();
    client = new TS7Client;
    initWidget();
    config = new OCRConfig("config1.txt");
    config->PrintConfigInfo();

    det = new DBDetector(config->det_model_dir, config->use_gpu, config->gpu_id,
                         config->gpu_mem, config->cpu_math_library_num_threads,
                         config->use_mkldnn, config->max_side_len, config->det_db_thresh,
                         config->det_db_box_thresh, config->det_db_unclip_ratio,
                         config->visualize, config->use_tensorrt, config->use_fp16);

    if (config->use_angle_cls == true)
    {
        cls = new Classifier(config->cls_model_dir, config->use_gpu, config->gpu_id,
                             config->gpu_mem, config->cpu_math_library_num_threads,
                             config->use_mkldnn, config->cls_thresh,
                             config->use_tensorrt, config->use_fp16);
    }

    rec = new CRNNRecognizer(config->rec_model_dir, config->use_gpu, config->gpu_id,
                             config->gpu_mem, config->cpu_math_library_num_threads,
                             config->use_mkldnn, config->char_list_file,
                             config->use_tensorrt, config->use_fp16);

    recognitionCompletedFlag = false;
    isCollecting = false;
    totalImages = 0;
    ngImages = 0;
    //    ui->dateEdit->setWordWrapMode(QTextOption::WordWrap);

    allResults = "";
    connect(timer, &QTimer::timeout, this, &Widget::rightremove);

    // 设置默认值
    setupDefaultValues();

    loadSettings();

    connect(this, &Widget::sendLineEditValue,
            &capsuleDetector, &CapsuleDetector::receiveLineEditValue);

    // ---- 1. 滑窗 → QLineEdit：滑窗拖动时，更新输入框文本 ----
    connect(ui->HSV1, &QSlider::valueChanged, this, [=](int value) {
        ui->lineEdit_5->setText(QString::number(value));
    });

    connect(ui->HSV2, &QSlider::valueChanged, this, [=](int value) {
        ui->lineEdit_9->setText(QString::number(value));
    });

    connect(ui->HSV3, &QSlider::valueChanged, this, [=](int value) {
        ui->lineEdit_10->setText(QString::number(value));
    });

    connect(ui->ConfidenceSlider, &QSlider::valueChanged, this, [=](int value) {
        ui->lineEdit_11->setText(QString::number(value));
    });

    connect(ui->IouSlider, &QSlider::valueChanged, this, [=](int value) {
        ui->lineEdit_15->setText(QString::number(value));
    });

    // ---- 2. QLineEdit → 滑窗：输入框文本变化时，解析数值并更新滑窗 ----
    connect(ui->lineEdit_5, &QLineEdit::textChanged, this, [=](const QString &text) {
        bool isOk = false;
        double inputVal = text.toDouble(&isOk);
        if (isOk) { // 解析成功时，更新滑窗值（滑窗为int型，需取整）
            ui->HSV1->setValue(qRound(inputVal));
        }
    });

    connect(ui->lineEdit_9, &QLineEdit::textChanged, this, [=](const QString &text) {
        bool isOk = false;
        double inputVal = text.toDouble(&isOk);
        if (isOk) { // 解析成功时，更新滑窗值（滑窗为int型，需取整）
            ui->HSV2->setValue(qRound(inputVal));
        }
    });

    connect(ui->lineEdit_10, &QLineEdit::textChanged, this, [=](const QString &text) {
        bool isOk = false;
        double inputVal = text.toDouble(&isOk);
        if (isOk) { // 解析成功时，更新滑窗值（滑窗为int型，需取整）
            ui->HSV3->setValue(qRound(inputVal));
        }
    });

    connect(ui->lineEdit_11, &QLineEdit::textChanged, this, [=](const QString &text) {
        bool isOk = false;
        double inputVal = text.toDouble(&isOk);
        if (isOk) { // 解析成功时，更新滑窗值（滑窗为int型，需取整）
            ui->ConfidenceSlider->setValue(qRound(inputVal));
        }
    });

    connect(ui->lineEdit_15, &QLineEdit::textChanged, this, [=](const QString &text) {
        bool isOk = false;
        double inputVal = text.toDouble(&isOk);
        if (isOk) { // 解析成功时，更新滑窗值（滑窗为int型，需取整）
            ui->IouSlider->setValue(qRound(inputVal));
        }
    });




}

Widget::~Widget()
{
    delete ui;
    delete myImage;
    // delete zhuizong;
    if (m_pcMyCamera)
    {
        m_pcMyCamera->Close();
        delete m_pcMyCamera;
        m_pcMyCamera = NULL;
    }
    if (myThread->isRunning())
    {
        myThread->requestInterruption();
        myThread->wait();
        delete myThread;
    }
    delete templatematch;
    QString filePath = "muban.png";

    QFile file(filePath);
    if (file.exists())
    {
        file.remove();
    }
}

void Widget::initWidget()
{

    // 初始化变量
    m_bOpenDevice = false;
    // 检测阈值调整
    ui->minarea->setText(QString("%1").arg(20000));
    ui->circularityThresh->setText(QString("%1").arg(0.5));
    ui->areaRatioThresh->setText(QString("%1").arg(0.7));
    ui->axisRatioMin->setText(QString("%1").arg(0.85));
    ui->axisRatioMax->setText(QString("%1").arg(0.99));
    // HSV参数设置

    // 生成保存图片的文件夹
    QString imagePath = QDir::currentPath() + "/myImage/";
    QDir dstDir(imagePath);
    if (!dstDir.exists())
    {
        if (!dstDir.mkdir(imagePath))
        {
            qDebug() << "创建Image文件夹失败！";
            // return;
        }
    }

    // 图像指针对象
    myImage = new Mat();

    // 线程对象实例化
    myThread = new MyThread();

    templatematch = new TemplateMatch();

    connect(myThread, SIGNAL(signal_messImage(cv::Mat *)), this, SLOT(slot_displayAndDetect(cv::Mat *)));

    QObject::connect(myThread, &MyThread::signal_sendForDetection, this, [this](cv::Mat *img, Rect2d rect)
    {
        //        if (ui->comboBox_4->currentIndex() == 2) {
        //            this->slot_readAndDetect(img, rect);       //OCR

        //        } else if(ui->comboBox_4->currentIndex() == 0) {
        //            this->slot_readAndDetect3(img, rect);      //模板匹配

        //        }
        //        else if(ui->comboBox_4->currentIndex() == 1){
        this->slot_readAndDetect6(img, rect); // 筷子检测

        //        }
    });
    connect(this, &Widget::detectionFinished,
            myThread, &MyThread::onDetectionFinished);
    //    connect(myThread, SIGNAL(signal_sendForDetection2(cv::Mat*)), this, SLOT(slot_readAndDetect2(cv::Mat*)));
    connect(myThread, SIGNAL(signal_cleanlabel()), this, SLOT(slot_clearResultLabel()));
    //    connect(this,&Widget::judgenumber,myThread,&MyThread::judgenumber);
    connect(this, &Widget::rotate, myThread, &MyThread::receiveangle);
    //    connect(this,&Widget::shibienum,myThread,&MyThread::shibienum);
    //    connect(this,&Widget::choiceto,myThread,&MyThread::choice);
    connect(this, &Widget::sendDataTo, myThread, &MyThread::received); // 相机延时
    connect(this, &Widget::imgshibie, templatematch, &TemplateMatch::receshibie);
    connect(this, &Widget::caijianchicun, templatematch, &TemplateMatch::caijiansize);
    connect(this, &Widget::kernal, templatematch, &TemplateMatch::kernel);
    connect(this, &Widget::ssim, templatematch, &TemplateMatch::ssimvalue);
}

cv::Mat QImage2cvMat(QImage image)
{
    cv::Mat mat;
    // qDebug() << image.format();
    switch (image.format())
    {
    case QImage::Format_ARGB32:
    case QImage::Format_RGB32:
    case QImage::Format_ARGB32_Premultiplied:
    {
        cv::Mat mat_temp = cv::Mat(image.height(), image.width(), CV_8UC4, (void *)image.constBits(), image.bytesPerLine());
        cvtColor(mat_temp, mat, cv::COLOR_BGRA2BGR);
    }
        break;
    case QImage::Format_RGB888:
        mat = cv::Mat(image.height(), image.width(), CV_8UC3, (void *)image.constBits(), image.bytesPerLine());
        break;
    case QImage::Format_Indexed8:
        mat = cv::Mat(image.height(), image.width(), CV_8UC1, (void *)image.constBits(), image.bytesPerLine());
        break;
    }
    return mat;
}

string Widget::qstr2str(const QString qstr)
{
    QByteArray cdata = qstr.toLocal8Bit();
    return std::string(cdata);
}

void Widget::rightremove()
{
    if (!client->Connected())
    { // 未连接则不执行
        //        QMessageBox::warning(this, "提示", "PLC未连接！");
        return;
    }

    uint8_t value = 0; // 从用户界面获取BYTE值

    byte remove_data[1] = {0}; // Buffer to hold the data to write to PLC

    // 设置要写入的字节
    remove_data[0] = (unsigned char)(0xFF & value);

    // 写入DB1的1033位置，写入1个字节
    int tmp2 = client->WriteArea(S7AreaDB, 1, 1033, 1, S7WLByte, remove_data); // 使用S7WLByte确保只写入1个字节
    if (tmp2 != 0)
    {
        QMessageBox::warning(this, "error", "设置失败");
    }
    // 停止定时器，避免重复调用
    timer->stop();
}

void Widget::wrongremove()
{
    if (!client->Connected())
    { // 未连接则不执行
        //        QMessageBox::warning(this, "提示", "PLC未连接！");
        return;
    }

    uint8_t value = 49; // 从用户界面获取BYTE值

    byte remove_data[1] = {0}; // Buffer to hold the data to write to PLC

    // 设置要写入的字节
    remove_data[0] = (unsigned char)(0xFF & value);

    // 写入DB1的1033位置，写入1个字节
    int tmp2 = client->WriteArea(S7AreaDB, 1, 1033, 1, S7WLByte, remove_data); // 使用S7WLByte确保只写入1个字节
    if (tmp2 != 0)
    {
        QMessageBox::warning(this, "error", "设置失败");
    }
    else
    {
        // 启动定时器，100毫秒后调用 rightremove 函数
        timer->start(100);
    }
}

void Widget::saveImage(QString format, QString savePath)
{
    if (ui->image_undetected->pixmap() == NULL)
    {
        QMessageBox::warning(this, "警告", "保存失败,未采集到图像！");
        return;
    }
    QPixmap pixmap = *(ui->image_undetected->pixmap());
    QImage img = pixmap.toImage();

    // 调用 QImageToMat 函数，获取 cv::Mat*
    Mat *image = QImageToMat(img);
    // Ensure the format does not contain a dot
    if (format.startsWith("."))
    {
        format = format.mid(1);
    }

    // QPixmap方法保存在程序运行目录
    // format: bmp tif png jpg
    //    QString savePath = QDir::currentPath() + "/myImage/ng/";

    // Ensure the directory exists
    QDir dir;
    if (!dir.mkpath(savePath))
    {
        qDebug() << "目录创建失败！";
        QMessageBox::warning(this, "警告", "保存失败，无法创建目录！");
        return;
    }

    QString curDate = QDateTime::currentDateTime().toString("yyyyMMdd-hhmmss.zzz");
    QString saveName = savePath + curDate + "." + format;

    // 获取选择框
    QRect selectionRect = imageLabel->getSelectionRect();

    cv::Mat croppedImage;

    if (selectionRect.isNull())
    {
        // 如果没有选择框，使用原图像
        // croppedImage = *image;
        return;
    }
    else
    {
        // 将选择框从 QLabel 的坐标转换为图像的坐标
        double xRatio = static_cast<double>(image->cols) / imageLabel->width();
        double yRatio = static_cast<double>(image->rows) / imageLabel->height();

        cv::Rect roi(
                    static_cast<int>(selectionRect.left() * xRatio),
                    static_cast<int>(selectionRect.top() * yRatio),
                    static_cast<int>(selectionRect.width() * xRatio),
                    static_cast<int>(selectionRect.height() * yRatio));

        // 确保 ROI 在图像边界内
        roi &= cv::Rect(0, 0, image->cols, image->rows);

        if (roi.width <= 0 || roi.height <= 0)
        {
            // 如果 ROI 无效，直接使用原图像
            // croppedImage = *image;
            return;
        }
        else
        {
            // 提取 ROI
            croppedImage = (*image)(roi);
        }
    }
    muban = &croppedImage;
    // const QPixmap *curImage = ui->image_undetected->pixmap();
    string savename = "muban.png";
    if (cv::imwrite(savename, croppedImage))
    {
        QMessageBox::information(this, "提示", "模板muban.jpg保存成功！");
        // emit imgmuban(muban);
    }
    else
    {
        QMessageBox::warning(this, "警告", "保存失败！");
    }
    delete image;
}

// void Widget::slot_displayAndDetect(Mat *image)
//{
//     //    // 检查复选框的状态
//     //    bool leftright = ui->checkBox_left->isChecked();
//     //    bool updown = ui->checkBox_up->isChecked();
//     //    bool switchleft = ui->checkBox_switchleft->isChecked();
//     //    bool switchright = ui->checkBox_switchright->isChecked();
//     //    bool switchover = ui->checkBox_switchover->isChecked();

//    Mat processedImage;
//    Mat rotatedImage;

//    rotatedImage = *image; // 不进行旋转

//    processedImage = rotatedImage; // 不进行翻转

//    *image = processedImage;

//    QImage QmyImage;
//    if (processedImage.channels() == 3)
//    {
//        cv::cvtColor(processedImage, processedImage, cv::COLOR_BGR2RGB);
//        QmyImage = QImage((const unsigned char *)(processedImage.data), processedImage.cols, processedImage.rows, QImage::Format_RGB888);
//    }
//    else
//    {
//        QmyImage = QImage((const unsigned char *)(processedImage.data), processedImage.cols, processedImage.rows, QImage::Format_Indexed8);
//    }

//    // 缩放并显示图像
//    QmyImage = QmyImage.scaled(ui->image_undetected->size(), Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
//    ui->image_undetected->setPixmap(QPixmap::fromImage(QmyImage));
//    ui->image_undetected->setAlignment(Qt::AlignCenter);
//    ui->image_undetected->setScaledContents(true);
//    ui->image_undetected->update();
//}
void Widget::slot_displayAndDetect(cv::Mat *image)
{
    // ✅ 使用 unique_ptr 接管所有权并自动管理内存
    std::unique_ptr<cv::Mat> imagePtr(image);

    // 验证图像有效性
    if (!imagePtr || imagePtr->empty()) {
        qDebug() << "Invalid or empty image in slot_displayAndDetect";
        return;
    }

    QImage QmyImage;
    if (imagePtr->channels() == 3)
    {
        cv::Mat rgbImage;
        cv::cvtColor(*imagePtr, rgbImage, cv::COLOR_BGR2RGB);
        QmyImage = QImage(rgbImage.data, rgbImage.cols, rgbImage.rows,
                          static_cast<int>(rgbImage.step[0]), QImage::Format_RGB888).copy();
    }
    else
    {
        QmyImage = QImage(imagePtr->data, imagePtr->cols, imagePtr->rows,
                          static_cast<int>(imagePtr->step[0]), QImage::Format_Indexed8).copy();
    }

    QmyImage = QmyImage.scaled(ui->image_undetected->size(),
                               Qt::IgnoreAspectRatio,
                               Qt::SmoothTransformation);
    ui->image_undetected->setPixmap(QPixmap::fromImage(QmyImage));
    ui->image_undetected->setAlignment(Qt::AlignCenter);
    ui->image_undetected->setScaledContents(true);
    ui->image_undetected->update();

    // ✅ unique_ptr会在函数结束时自动delete imagePtr
    // 不需要手动delete
}

// 胶囊检测
void Widget::slot_readAndDetect5(cv::Mat *image, Rect2d diffbox)
{
    std::unique_ptr<cv::Mat> imagePtr(image);

    // 检查队列中的剔除时刻
    if (!removalQueue.empty() && totalImages >= removalQueue.front().second -1) {
        qDebug()<<"wrongindex"<<wrongindex;
        wrongremove();
        removalQueue.pop();
    }
    currentImagesSnapshot = totalImages;

    auto start = std::chrono::high_resolution_clock::now();

    // ✅ 检查有效性时使用 imagePtr
    if (!imagePtr || imagePtr->empty()) {
        qDebug() << "Error: Invalid input image.";
        return;  // unique_ptr 会自动删除
    }

    // ✅ 使用 *imagePtr 替代 *image
    img1 = *imagePtr;  // 这里会复制数据，之后就不依赖原指针了
    cv::Mat croppedImage;

    QRect detRect(0,0,0,0);
    QRect detRect1(0,0,0,0);

    imageLabel->setColor(color);

    if(judge) {
        j = 1;
        x++;
        judge = false;
    }

    if((j-1)%x == 0) {
        imageLabel->clearGreenRects();
        detectedRects.clear();
        string1.clear();
    }

    // ✅ 使用 imagePtr 访问成员
    double scaleX = static_cast<double>(ui->image_undetected->width()) / imagePtr->cols;
    double scaleY = static_cast<double>(ui->image_undetected->height()) / imagePtr->rows;
    int offsetX = (ui->image_undetected->width() - scaleX * imagePtr->cols) / 2;
    int offsetY = (ui->image_undetected->height() - scaleY * imagePtr->rows) / 2;

    if(first) {
        QRect selectionRect1(
                    static_cast<int>(diffbox.x * scaleX + offsetX),
                    static_cast<int>(diffbox.y * scaleY + offsetY),
                    static_cast<int>(diffbox.width * scaleX),
                    static_cast<int>(diffbox.height * scaleY)
                    );
        selectionRect = selectionRect1;
    } else {
        QRect selectionRect1(
                    static_cast<int>(diffbox.x),
                    static_cast<int>(diffbox.y),
                    static_cast<int>(diffbox.width),
                    static_cast<int>(diffbox.height)
                    );
        selectionRect = selectionRect1;
    }

    if (selectionRect.isNull()) {
        QMessageBox::warning(this, "警告", "没有选择区域！");
        return;  // unique_ptr 会自动删除
    }

    // ✅ 使用 imagePtr
    xRatio = static_cast<double>(imagePtr->cols) / imageLabel->width();
    yRatio = static_cast<double>(imagePtr->rows) / imageLabel->height();
    roi = cv::Rect(
                static_cast<int>(selectionRect.left() * xRatio),
                static_cast<int>(selectionRect.top() * yRatio),
                static_cast<int>(selectionRect.width() * xRatio),
                static_cast<int>(selectionRect.height() * yRatio)
                );

    // ✅ 使用 imagePtr
    roi &= cv::Rect(0, 0, imagePtr->cols, imagePtr->rows);
    if (roi.width <= 0 || roi.height <= 0) {
        QMessageBox::warning(this, "警告", "选择区域无效！");
        return;  // unique_ptr 会自动删除
    } else {
        // ✅ 使用 imagePtr
        croppedImage = (*imagePtr)(roi);
    }

    if (croppedImage.type() != CV_8UC3) {
        cv::Mat temp;
        cv::cvtColor(croppedImage, temp, cv::COLOR_GRAY2BGR);
        croppedImage = temp;
    }

    emit imgshibie(&croppedImage);

    ui->imagenum->setText(QString::number(totalImages));

    int capsuleCount = capsuleDetector.detectMissingCapsule(croppedImage);
    QString thresholdText = ui->lineEdit_14->text();
    int threshold = thresholdText.toInt();
    QString judgeResult = (capsuleCount == threshold) ? "yes" : "no";

    for (const auto& rect : detectedRects) {
        imageLabel->addSelectionRect(rect, 2);
    }
    imageLabel->update();

    if (j % x == 0)
    {
        if (judgeResult == "no")
        {
            if ((ui->comboBox->currentIndex() == 1) || (ui->comboBox->currentIndex() == 3))
            {
                // 获取保存目录
                QString saveDir = selectedDir + "/ng/";
                // 调用保存函数
                saveImage2("jpg", saveDir);
            }
            ngImages++;
            totalImages++;
            ui->resultlabel->setText(QString("<font size='10' color='red'>错误！</font>"));

            // 修改的剔除逻辑
            if (wrongindex == 0)
            {
                // wrongindex=0 时立即执行剔除
                qDebug() << "wrongindex=0, calling wrongremove immediately";
                wrongremove();
            }
            else
            {
                // wrongindex>0 时添加到队列，延迟执行
                qDebug() << "wrongindex=" << wrongindex << ", adding to queue for delayed removal";
                removalQueue.push(std::make_pair(totalImages, totalImages + wrongindex));
            }
        }
        else
        {
            totalImages++;
            if ((ui->comboBox->currentIndex() == 2) || (ui->comboBox->currentIndex() == 3))
            {
                // 获取保存目录
                QString saveDir = selectedDir + "/ok/";
                // 调用保存函数
                saveImage2("jpg", saveDir);
            }
            ui->resultlabel->setText(QString("<font size='10' color='SpringGreen'>正确！</font><br>"));
            rightremove();
        }
    }

    ui->ngnum->setText(QString("%1").arg(ngImages));
    ui->imagenum->setText(QString("%1").arg(totalImages));
    // 关键修改：将分子强制转换为double，确保浮点数除法
    double hegerate = (static_cast<double>(totalImages - ngImages) / totalImages) * 100;
    // 显示时控制小数位数（避免显示1.0为1）
    ui->lineBoxIndex_6->setText(QString("%1").arg(hegerate, 0, 'f', 2));
    // 只保留胶囊数量显示（模仿原有格式，橙色6号字）
    QString capsuleText = QString("<font size='6' color='orange'>胶囊个数:%1</font>")
            .arg(capsuleCount);

    // 保留原有的“正确/错误”提示样式
    QString statusText = (capsuleCount == threshold)
        ? "<center><font style='font-family: SimHei; font-size: 40pt; color: SpringGreen;'>正确</font></center>"
        : "<center><font style='font-family: SimHei; font-size: 40pt; color: red;'>错误</font></center>";

    // 拼接文本：胶囊数量 → 正确/错误（用<br>换行）
    QString finalMsg = capsuleText + "<br>" + statusText;
    ui->resultlabel->setText(finalMsg);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    ui->speedLabel->setText(QString("耗时 %1 ms").arg(duration));

    j++;
    emit detectionFinished();
}


// 筷子检测
void Widget::slot_readAndDetect6(cv::Mat *image, Rect2d diffbox)
{
    // 检查队列中的剔除时刻
    if (!removalQueue.empty() && totalImages >= removalQueue.front().second - 1)
    {
        wrongremove();
        removalQueue.pop();
    }
    currentImagesSnapshot = totalImages;

    auto start = std::chrono::high_resolution_clock::now();

    if (!image || image->empty())
    {
        qDebug() << "Error: Invalid input image.";
        return;
    }

    img1 = *image;

    // 颜色设置和判断逻辑
    imageLabel->setColor(color);
    if (judge)
    {
        j = 1;
        x++;
        judge = false;
    }
    if ((j - 1) % x == 0)
    {
        imageLabel->clearGreenRects();
        detectedRects.clear();
        string1.clear();
    }

    // ROI区域设置（直接使用传入的diffbox）
    cv::Rect roi = cv::Rect(
                static_cast<int>(diffbox.x),
                static_cast<int>(diffbox.y),
                static_cast<int>(diffbox.width),
                static_cast<int>(diffbox.height));

    // 确保ROI在图像边界内
    roi &= cv::Rect(0, 0, image->cols, image->rows);

    // 验证ROI区域有效性
    if (roi.width <= 0 || roi.height <= 0)
    {
        QMessageBox::warning(this, "警告", "选择区域无效！");
        return;
    }

    // 提取ROI并转换格式
    cv::Mat croppedImage = (*image)(roi);
    if (croppedImage.type() != CV_8UC3)
    {
        cv::cvtColor(croppedImage, croppedImage, cv::COLOR_GRAY2BGR);
    }

    cv::Mat finalImage = croppedImage; // 默认使用完整的 croppedImage
    cv::Point roiOffset(0, 0); // 用于记录偏移量

    if (imageLabel->hasRedRect()) {
        QRect userROI = imageLabel->getRedRect();

        // 将 QRect 转换为 cv::Rect
        double scaleX = static_cast<double>(croppedImage.cols) / imageLabel->getDisplayWidth();
        double scaleY = static_cast<double>(croppedImage.rows) / imageLabel->getDisplayHeight();

        // 将显示坐标转换为原始图像坐标
        cv::Rect cvUserROI(
                    static_cast<int>(userROI.x() * scaleX),
                    static_cast<int>(userROI.y() * scaleY),
                    static_cast<int>(userROI.width() * scaleX),
                    static_cast<int>(userROI.height() * scaleY)
                    );

        // 确保用户框在 croppedImage 范围内
        cvUserROI &= cv::Rect(0, 0, croppedImage.cols, croppedImage.rows);

        if (cvUserROI.width > 0 && cvUserROI.height > 0) {
            finalImage = croppedImage(cvUserROI);
            roiOffset = cvUserROI.tl(); // 记录偏移量
        }
    }

    emit imgshibie(&finalImage);

    // 录制相关
    if (isRecording)
    {
        std::lock_guard<std::mutex> lock(queueMutex);

        if (frameQueue.size() < 30)
        {
            frameQueue.push(croppedImage.clone());
        }
        else
        {
            qDebug() << "帧队列已满，丢弃帧";
        }
    }

    // =============  餐具检测部分（新）  =============

    // 创建餐具检测器实例（建议作为类成员变量以避免重复加载模型）
    static CutleryDetector detector;
    static bool modelLoaded = false;

    // 首次加载模型
    if (!modelLoaded) {
        QString modelPath = "best.onnx";  // 模型路径，可以从UI获取
        if (detector.loadModel(modelPath.toStdString())) {
            qDebug() << "YOLO模型加载成功:" << modelPath;
            modelLoaded = true;


            int confidence = ui->ConfidenceSlider->value();
            int iou = ui->IouSlider->value();

            // 设置检测参数（可选）
            detector.setConfidenceThreshold(confidence);  // 从UI读取或使用默认值
            detector.setIOUThreshold(iou);
            //漏检减小IOU,重复框增大IOU
        } else {
            qDebug() << "错误: YOLO模型加载失败!";
            QMessageBox::critical(this, "错误", "无法加载检测模型 best.onnx");
            delete image;
            return;
        }
    }

    int expectedChopsticks = 2;
    int expectedSpoons = 1;

    // 执行检测
    int chopsticksCount = 0;
    int spoonsCount = 0;
    DetectionResult result;

    bool detectSuccess = detector.detectImage(finalImage, result, false);

    if (detectSuccess) {
        chopsticksCount = result.chopsticksCount;
        spoonsCount = result.spoonsCount;
        qDebug()<<"kuaizi"<<chopsticksCount;
        qDebug()<<"shaozi"<<spoonsCount;

        // 清空之前的检测框
        detectedRects.clear();
        imageLabel->clearGreenRects();

        // ============= 修正版坐标转换（考虑保持宽高比） =============

        // 1. 根据你的ImageLabel设置，它使用Qt::KeepAspectRatio
        // 所以需要统一的缩放比例，而不是分别的scaleX和scaleY

        double scaleX = static_cast<double>(imageLabel->width()) / croppedImage.cols;
        double scaleY = static_cast<double>(imageLabel->height()) / croppedImage.rows;

        // 保持宽高比，使用较小的缩放比例
        double actualScale = std::min(scaleX, scaleY);

        // 重新计算偏移量（基于实际缩放后的尺寸）
        int scaledWidth = static_cast<int>(croppedImage.cols * actualScale);
        int scaledHeight = static_cast<int>(croppedImage.rows * actualScale);
        int offsetX = (imageLabel->width() - scaledWidth) / 2;
        int offsetY = (imageLabel->height() - scaledHeight) / 2;

        // 3. 转换每个检测框
        for (const auto &detection : result.detections) {
            cv::Rect box = detection.box;

            // 检测框在croppedImage中的坐标
            double croppedX = box.x + roiOffset.x;
            double croppedY = box.y + roiOffset.y;

            // 使用统一缩放比例转换到ImageLabel坐标
            QRect selectionRect(
                        static_cast<int>(croppedX * actualScale + offsetX),
                        static_cast<int>(croppedY * actualScale + offsetY),
                        static_cast<int>(box.width * actualScale),
                        static_cast<int>(box.height * actualScale)
                        );

            detectedRects.push_back(selectionRect);

            // 根据类别选择颜色
            int rectColor = 2; // 默认绿色


            imageLabel->addSelectionRect(selectionRect, rectColor);
        }

    } else {
        chopsticksCount = 0;
        spoonsCount = 0;
        detectedRects.clear();
        imageLabel->clearGreenRects();
    }

    // 更新检测框显示
    imageLabel->update();
    // =============  餐具检测部分结束  ============

    // 显示详细检测信息
    if (detectSuccess && !result.detections.empty())
    {
       // 显示第一个检测结果的详细信息（用于调试）
        const DetectionInfo &firstDet = result.detections[0];
        ui->minAreashow->setText(QString::number(firstDet.box.area(), 'f', 1));
        ui->circularityThreshshow->setText(QString::number(firstDet.confidence, 'f', 5));
        ui->areaRatioThreshshow->setText(firstDet.className.c_str());
        ui->axisRatioMinshow->setText(QString("ID: %1").arg(firstDet.classId));

        ui->minAreashow->repaint();
        ui->circularityThreshshow->repaint();
        ui->areaRatioThreshshow->repaint();
        ui->axisRatioMinshow->repaint();
    }
    else
    {
        // 没有检测到时，显示默认值
        ui->minAreashow->setText("--");
        ui->circularityThreshshow->setText("--");
        ui->areaRatioThreshshow->setText("--");
        ui->axisRatioMinshow->setText("--");
    }

    // 更新检测框显示
    imageLabel->update();

    // 每x张图片处理一次结果
    if (j % x == 0)
    {
        // 判断检测结果是否符合预期
        bool isCorrect = (chopsticksCount == expectedChopsticks &&
                          spoonsCount == expectedSpoons);

        QString Msg = QString("<font size='6' color='orange'>筷子:%1 勺子:%2</font>")
                .arg(chopsticksCount)
                .arg(spoonsCount);

        // 新增：根据检测结果添加“正确”或“错误”提示
        QString statusText = isCorrect
            ? "<center><font style='font-family: SimHei; font-size: 40pt; color: SpringGreen;'>正确</font></center>"
            : "<center><font style='font-family: SimHei; font-size: 40pt; color: red;'>错误</font></center>";
        QString finalMsg = Msg + "<br>" + statusText;
        ui->resultlabel->setText(finalMsg);

        if (!isCorrect)
        {
            // 错误情况原有逻辑...
            if ((ui->comboBox->currentIndex() == 1) || (ui->comboBox->currentIndex() == 3))
            {
                saveImage2("jpg", selectedDir + "/ng/");
            }
            rightremove();
        }
        else
        {
            // 正确情况原有逻辑...
            totalImages++;
            if ((ui->comboBox->currentIndex() == 2) || (ui->comboBox->currentIndex() == 3))
            {
                saveImage2("jpg", selectedDir + "/ok/");
            }
            if (wrongindex == 0)
            {
                wrongremove();
            }
            else
            {
                removalQueue.push(std::make_pair(totalImages, totalImages + wrongindex));
            }
        }
    }

    delete image;

    // 更新UI显示
    ui->imagenum->setText(QString::number(totalImages));
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    ui->speedLabel->setText(QString("检测耗时 %1 毫秒").arg(duration));
    j++;

    emit detectionFinished();
}

// 模板匹配
void Widget::slot_readAndDetect4(cv::Mat *image, Rect2d diffbox)
{
    // 检查队列中的剔除时刻
    if (!removalQueue.empty() && totalImages >= removalQueue.front().second - 1)
    {
        wrongremove();
        removalQueue.pop();
    }
    currentImagesSnapshot = totalImages;

    auto start = std::chrono::high_resolution_clock::now();

    if (!image || image->empty())
    {
        qDebug() << "Error: Invalid input image.";
        return;
    }

    img1 = *image;

    // 颜色设置和判断逻辑
    imageLabel->setColor(color);
    if (judge)
    {
        j = 1;
        x++;
        judge = false;
    }
    if ((j - 1) % x == 0)
    {
        imageLabel->clearGreenRects();
        detectedRects.clear();
        string1.clear();
    }

    // ROI区域设置（直接使用传入的diffbox）
    cv::Rect roi = cv::Rect(
                static_cast<int>(diffbox.x),
                static_cast<int>(diffbox.y),
                static_cast<int>(diffbox.width),
                static_cast<int>(diffbox.height));

    // 确保ROI在图像边界内
    roi &= cv::Rect(0, 0, image->cols, image->rows);

    // 验证ROI区域有效性
    if (roi.width <= 0 || roi.height <= 0)
    {
        QMessageBox::warning(this, "警告", "选择区域无效！");
        return;
    }

    // 提取ROI并转换格式
    cv::Mat croppedImage = (*image)(roi);
    if (croppedImage.type() != CV_8UC3)
    {
        cv::cvtColor(croppedImage, croppedImage, cv::COLOR_GRAY2BGR);
    }

    emit imgshibie(&croppedImage);

    // 模板匹配和判断
    int threshold = ui->lineEdit_yuzhi->text().toInt();
    int ssimvalue = 100 * templatematch->run4_twostage(templateImg, 0.5);
    qDebug() << "a";
//    ui->lineBoxIndex->setText(QString::number(ssimvalue));

    // 更新检测框
    for (const auto &rect : detectedRects)
    {
        imageLabel->addSelectionRect(rect, 2);
    }
    imageLabel->update();

    // 每x张图片处理一次结果
    if (j % x == 0)
    {
        if (ssimvalue <= threshold)
        {
            // 错误情况
            if ((ui->comboBox->currentIndex() == 1) || (ui->comboBox->currentIndex() == 3))
            {
                saveImage2("jpg", selectedDir + "/ng/");
            }
            ui->resultlabel->setText(QString("<font size='10' color='red'>错误！</font>"));
            rightremove();
        }
        else
        {
            // 正确情况
            totalImages++;
            if ((ui->comboBox->currentIndex() == 2) || (ui->comboBox->currentIndex() == 3))
            {
                saveImage2("jpg", selectedDir + "/ok/");
            }
            ui->resultlabel->setText(QString("<font size='10' color='SpringGreen'>正确！</font><br>"));

            // 剔除逻辑
            if (wrongindex == 0)
            {
                wrongremove();
            }
            else
            {
                removalQueue.push(std::make_pair(totalImages, totalImages + wrongindex));
            }
        }
    }

    // 更新UI显示
    ui->imagenum->setText(QString::number(totalImages));
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    ui->speedLabel->setText(QString("检测耗时 %1 毫秒").arg(duration));
    j++;
}
// void Widget::slot_readAndDetect4(cv::Mat *image,Rect2d diffbox)
//{
//     // 检查队列中的剔除时刻
//     if (!removalQueue.empty() && totalImages >= removalQueue.front().second -1) {
//         // 到达剔除时刻，调用 wrongremove2() 并移除队列中的记录
//         wrongremove();
//         removalQueue.pop();
//     }
//     currentImagesSnapshot = totalImages; // 每次循环中记录当前 totalImages 的快照
//     //qDebug()<<"shibie";
//     auto start = std::chrono::high_resolution_clock::now();
//     if (!image || image->empty()) {
//         qDebug() << "Error: Invalid input image.";
//         return;
//     }

//    img1=*image;
//    cv::Mat croppedImage;

//    //vector<QRect> detectedRects;
//    QRect detRect(0,0,0,0);
//    QRect detRect1(0,0,0,0);
//    // 1红色2绿色3蓝色
//    imageLabel->setColor(color);
//    //imageLabel->clearGreenRects();
//    if(judge)
//    {
//        j=1;
//        x++;
//        judge=false;
//    }
//    if((j-1)%x==0)
//    {
//        imageLabel->clearGreenRects();
//        detectedRects.clear();
//        string1.clear();
//    }
//    double scaleX = static_cast<double>(ui->image_undetected->width()) / image->cols;
//    double scaleY = static_cast<double>(ui->image_undetected->height()) / image->rows;
//    int offsetX = (ui->image_undetected->width() - scaleX * image->cols) /2;
//    int offsetY = (ui->image_undetected->height() - scaleY * image->rows) /2;
//    if(first)
//    {
//        QRect selectionRect1(
//                    static_cast<int>(diffbox.x * scaleX + offsetX),
//                    static_cast<int>(diffbox.y * scaleY + offsetY),
//                    static_cast<int>(diffbox.width * scaleX),
//                    static_cast<int>(diffbox.height * scaleY)
//                    );
//        selectionRect=selectionRect1;
//        //        QRect selectionRectmuban(
//        //                    static_cast<int>(pt1.x * scaleX + offsetX),
//        //                    static_cast<int>(pt1.y * scaleY + offsetY),
//        //                    static_cast<int>(pt2.x * scaleX ),
//        //                    static_cast<int>(pt2.y * scaleY )
//        //                    );
//    }
//    else
//    {
//        QRect selectionRect1(
//                    static_cast<int>(diffbox.x ),
//                    static_cast<int>(diffbox.y),
//                    static_cast<int>(diffbox.width ),
//                    static_cast<int>(diffbox.height)
//                    );
//        selectionRect=selectionRect1;
//    }
//    // 确保有有效的选择区域
//    if (selectionRect.isNull()) {
//        QMessageBox::warning(this, "警告", "没有选择区域！");
//        return;

//    }
//    xRatio = static_cast<double>(image->cols) / imageLabel->width();
//    yRatio = static_cast<double>(image->rows) / imageLabel->height();
//    roi=cv::Rect(
//                static_cast<int>(selectionRect.left() * xRatio),
//                static_cast<int>(selectionRect.top() * yRatio),
//                static_cast<int>(selectionRect.width() * xRatio),
//                static_cast<int>(selectionRect.height() * yRatio)

//                );
//    roi &= cv::Rect(0, 0, image->cols, image->rows);
//    if (roi.width <= 0 || roi.height <= 0) {
//        QMessageBox::warning(this, "警告", "选择区域无效！");
//        return;
//    } else {
//        // 提取 ROI
//        croppedImage = (*image)(roi);
//    }
//    if (croppedImage.type() != CV_8UC3)
//    {
//        cv::Mat temp;
//        cv::cvtColor(croppedImage, temp, cv::COLOR_GRAY2BGR);
//        croppedImage = temp;

//    }
//    emit imgshibie(&croppedImage);

//    //    QString target_qstring = setdatetime();
//    //    std::string target_string = target_qstring.toStdString();
//    ui->imagenum->setText(QString::number(totalImages));
//    std::vector<std::vector<std::vector<int>>> boxes;
//    //执行模板匹配
//    QString text = ui->lineEdit_yuzhi->text();
//    int number = text.toDouble();
////    QString totalnum = ui->lineEdit_14->text();

////    int number1 =totalnum.toInt();
//    int ssimvalue=100*templatematch->run4(templateImg);
//    ui->lineBoxIndex->setText(QString::number(ssimvalue));//输出相似度
//    //判断是否达到用户阈值
//    QString judge=(ssimvalue > number ? "yes" : "no");
//    for (const auto& rect : detectedRects) {
//        imageLabel->addSelectionRect(rect, 2);
//    }
//    imageLabel->update();

//    if(j%x==0)
//    {

//        if(judge=="no")
//        {
//            if ((ui->comboBox->currentIndex() == 1)||(ui->comboBox->currentIndex() == 3))
//            {
//                // 获取保存目录
//                QString saveDir = selectedDir + "/ng/";
//                // 调用保存函数（传入完整文件路径）
//                saveImage2("jpg", saveDir);  // 注意：函数名修改为 saveImage2
//            }
////            ngImages++;
////            totalImages++;
//            ui->resultlabel->setText(QString("<font size='10' color='red'>错误！</font>"));
//            rightremove();
//        }
//        else{
//            //        if(std::find(string1.begin(), string1.end(), target_string) != string1.end())
//            //if(allResults==target_string)
//            {
//                totalImages++;
//                if ((ui->comboBox->currentIndex() == 2)||(ui->comboBox->currentIndex() == 3))
//                {
//                    // 获取保存目录
//                    QString saveDir = selectedDir + "/ok/";

//                    // 调用保存函数（传入完整文件路径）
//                    saveImage2("jpg", saveDir);  // 注意：函数名修改为 saveImage2
//                }
//                // 如果包含目标字符串，显示正确，设置绿色字体，字号为 5
//                ui->resultlabel->setText(QString("<font size='10' color='SpringGreen'>正确！</font><br>"));
//                // 修改的剔除逻辑
//                if (wrongindex == 0) {
//                    // wrongindex=0 时立即执行剔除
//                    qDebug() << "wrongindex=0, calling wrongremove immediately";
//                    wrongremove();
//                } else {
//                    // wrongindex>0 时添加到队列，延迟执行
//                    qDebug() << "wrongindex=" << wrongindex << ", adding to queue for delayed removal";
//                    removalQueue.push(std::make_pair(totalImages, totalImages + wrongindex));
//                }
//            }

//        }
//    }
////    double  hegerate;
////    hegerate = (1-ngImages / totalImages) * 100;
////    QString str1 = QString::number(hegerate, 'f', 1);
////    ui->lineBoxIndex_6->setText(str1);
////    ui->ngnum->setText(QString("%1").arg(ngImages));
//    ui->imagenum->setText(QString("%1").arg(totalImages));
//    auto end = std::chrono::high_resolution_clock::now();
//    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
//    ui->speedLabel->setText(QString("检测耗时 %1 毫秒").arg(duration));
//    //    totalTime = totalTime + static_cast<double>(duration)/1000;
//    j++;
//}


//圆形检测
void Widget::slot_readAndDetect7(cv::Mat *image, Rect2d diffbox)
{
    // 检查队列中的剔除时刻
    if (!removalQueue.empty() && totalImages >= removalQueue.front().second - 1)
    {
        wrongremove();
        removalQueue.pop();
    }
    currentImagesSnapshot = totalImages;

    auto start = std::chrono::high_resolution_clock::now();

    if (!image || image->empty())
    {
        qDebug() << "Error: Invalid input image.";
        return;
    }

    img1 = *image;

    // 颜色设置和判断逻辑
    imageLabel->setColor(color);
    if (judge)
    {
        j = 1;
        x++;
        judge = false;
    }
    if ((j - 1) % x == 0)
    {
        imageLabel->clearGreenRects();
        detectedRects.clear();
        string1.clear();
    }

    // ROI区域设置（直接使用传入的diffbox）
    cv::Rect roi = cv::Rect(
                static_cast<int>(diffbox.x),
                static_cast<int>(diffbox.y),
                static_cast<int>(diffbox.width),
                static_cast<int>(diffbox.height));

    // 确保ROI在图像边界内
    roi &= cv::Rect(0, 0, image->cols, image->rows);

    // 验证ROI区域有效性
    if (roi.width <= 0 || roi.height <= 0)
    {
        QMessageBox::warning(this, "警告", "选择区域无效！");
        return;
    }

    // 提取ROI并转换格式
    cv::Mat croppedImage = (*image)(roi);
    if (croppedImage.type() != CV_8UC3)
    {
        cv::cvtColor(croppedImage, croppedImage, cv::COLOR_GRAY2BGR);
    }
    // cv::GaussianBlur(croppedImage, croppedImage, cv::Size(5, 5), 1.5);

    cv::Mat finalImage = croppedImage; // 默认使用完整的 croppedImage
    cv::Point roiOffset(0, 0); // 用于记录偏移量

    if (imageLabel->hasRedRect()) {
        QRect userROI = imageLabel->getRedRect();

        // 将 QRect 转换为 cv::Rect
        double scaleX = static_cast<double>(croppedImage.cols) / imageLabel->getDisplayWidth();
        double scaleY = static_cast<double>(croppedImage.rows) / imageLabel->getDisplayHeight();

        // 将显示坐标转换为原始图像坐标
        cv::Rect cvUserROI(
                    static_cast<int>(userROI.x() * scaleX),
                    static_cast<int>(userROI.y() * scaleY),
                    static_cast<int>(userROI.width() * scaleX),
                    static_cast<int>(userROI.height() * scaleY)
                    );

        // 确保用户框在 croppedImage 范围内
        cvUserROI &= cv::Rect(0, 0, croppedImage.cols, croppedImage.rows);

        if (cvUserROI.width > 0 && cvUserROI.height > 0) {
            finalImage = croppedImage(cvUserROI);
            roiOffset = cvUserROI.tl(); // 记录偏移量
        }
    }

    emit imgshibie(&finalImage);
    //cv::imshow("sasas",finalImage);

    // 录制相关

    if (isRecording)
    {
        std::lock_guard<std::mutex> lock(queueMutex);

        if (frameQueue.size() < 30)
        {
            frameQueue.push(croppedImage.clone());
        }
        else
        {
            qDebug() << "帧队列已满，丢弃帧";
        }
    }

    // =============  圆检测部分  =============

    // 创建圆检测器实例（如果还没有的话，建议作为类成员变量）
    static CircleDetector detector; // 或者可以在类中定义为成员变量

    // 设置检测参数（可以根据需要调整）
    bool ok;
    double minArea = ui->minarea->text().toDouble(&ok);
    if (!ok)
        minArea = 40000; // 默认值

    double circularityThresh = ui->circularityThresh->text().toDouble(&ok);
    if (!ok)
        circularityThresh = 0.75;

    double areaRatioThresh = ui->areaRatioThresh->text().toDouble(&ok);
    if (!ok)
        areaRatioThresh = 0.70;

    double axisRatioMin = ui->axisRatioMin->text().toDouble(&ok);
    if (!ok)
        axisRatioMin = 0.75;

    double axisRatioMax = ui->axisRatioMax->text().toDouble(&ok);
    if (!ok)
        axisRatioMax = 0.95;

    int hsv1 = ui->HSV1->value();
    int hsv2 = ui->HSV2->value();
    int hsv3 = ui->HSV3->value();

    //    ui->lineEdit_5->setText(QString::number(hsv1, 'f', 1));
    //    ui->lineEdit_9->setText(QString::number(hsv2, 'f', 1));
    //    ui->lineEdit_10->setText(QString::number(hsv3, 'f', 1));

    detector.setHSVThresholds(hsv1, hsv2, hsv3); // 饱和度最小值, 色调最小值, 色调最大值
    detector.setMorphologyKernelSize(5);         // 形态学运算核大小

    std::vector<CircleInfo> circleResults;

    // 执行圆检测
    int circlenum = detector.detectCircles(
                //croppedImage,      // 输入图像
                finalImage,
                circleResults,     // 输出结果
                minArea,           // 最小面积阈值
                circularityThresh, // 圆度阈值
                areaRatioThresh,   // 面积比阈值
                axisRatioMin,      // 轴比下限阈值
                axisRatioMax,      // 轴比上限阈值
                true              // 不显示中间结果窗口
                );

    // 清空之前的检测框
    detectedRects.clear();
    for (auto &circle : circleResults) {
        // 圆心坐标加上偏移量
        circle.center.x += roiOffset.x;
        circle.center.y += roiOffset.y;

        // 轮廓点也需要转换
        for (auto &pt : circle.contour) {
            pt.x += roiOffset.x;
            pt.y += roiOffset.y;
        }
    }

    // =============  圆检测部分结束  ============

    if (!circleResults.empty())
    {
        const CircleInfo &circle = circleResults[0];

        ui->minAreashow->setText(QString::number(circle.area, 'f', 1));
        ui->circularityThreshshow->setText(QString::number(circle.circularity, 'f', 5));
        ui->areaRatioThreshshow->setText(QString::number(circle.areaRatio, 'f', 5));
        ui->axisRatioMinshow->setText(QString::number(circle.axisRatio, 'f', 5));

        ui->minAreashow->repaint();
        ui->circularityThreshshow->repaint();
        ui->areaRatioThreshshow->repaint();
        ui->axisRatioMinshow->repaint();
    }
    else
    {
        // 没有检测到轮廓时，显示默认值
        ui->minAreashow->setText("--");
        ui->circularityThreshshow->setText("--");
        ui->areaRatioThreshshow->setText("--");
        ui->axisRatioMinshow->setText("--");
    }
    // 更新检测框
    for (const auto &rect : detectedRects)
    {
        imageLabel->addSelectionRect(rect, 2);
    }
    imageLabel->update();

    // 每x张图片处理一次结果
    if (j % x == 0)
    {
        if (circlenum != 1)
        {
            // 错误情况
            if ((ui->comboBox->currentIndex() == 1) || (ui->comboBox->currentIndex() == 3))
            {
                saveImage2("jpg", selectedDir + "/ng/");
            }
            ui->resultlabel->setText(QString("<font size='10' color='red'>错误！</font>"));
            rightremove();
        }
        else
        {
            // 正确情况

            totalImages++;
            if ((ui->comboBox->currentIndex() == 2) || (ui->comboBox->currentIndex() == 3))
            {
                saveImage2("jpg", selectedDir + "/ok/");
            }
            ui->resultlabel->setText(QString("<font size='10' color='SpringGreen'>正确！</font><br>"));

            // 逻辑
            if (wrongindex == 0)
            {
                wrongremove();
            }
            else
            {
                removalQueue.push(std::make_pair(totalImages, totalImages + wrongindex));
            }
        }
    }
    delete image;

    // 发送完成信号，通知子线程可以继续了

    // 更新UI显示
    ui->imagenum->setText(QString::number(totalImages));
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    ui->speedLabel->setText(QString("检测耗时 %1 毫秒").arg(duration));
    j++;
    emit detectionFinished();
}


void Widget::slot_display()
{
    qDebug() << "continuous display ok";
    // 判断是黑白、彩色图像
    // QImage *QmyImage = new QImage();
    unique_ptr<QImage> QmyImage = make_unique<QImage>();
    if (myImage->channels() > 1)
    {
        *QmyImage = QImage((const unsigned char *)(myImage->data), myImage->cols, myImage->rows, QImage::Format_RGB888);
    }
    else
    {
        *QmyImage = QImage((const unsigned char *)(myImage->data), myImage->cols, myImage->rows, QImage::Format_Indexed8);
    }

    // 显示图像，保持比例缩放到尽可能占满控件
    QPixmap pixmap = QPixmap::fromImage(*QmyImage);
    QPixmap scaledPixmap = pixmap.scaled(ui->image_undetected->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation);
    ui->image_undetected->setPixmap(scaledPixmap);
    // delete QmyImage;
}

void Widget::slot_displayImage(QImage myImage)
{

    // 显示图像，保持比例缩放到尽可能占满控件
    QPixmap pixmap = QPixmap::fromImage(myImage);
    QPixmap scaledPixmap = pixmap.scaled(ui->image_undetected->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation);
    ui->image_undetected->setPixmap(scaledPixmap);
    ui->image_undetected->update();
}

void Widget::on_HandwareDetect_clicked()
{
    if (m_bOpenDevice)
    {
        QMessageBox::warning(this, "警告", "相机已连接！");
        return;
    }

    // 查找设备
    memset(&m_stDevList, 0, sizeof(MV_CC_DEVICE_INFO_LIST));
    int nRet = CMvCamera::EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, &m_stDevList);
    if (MV_OK != nRet || m_stDevList.nDeviceNum == 0)
    {
        QMessageBox::warning(this, "警告", "未找到相机设备！");
        return;
    }

    // 打开设备
    m_pcMyCamera = new CMvCamera;
    if (m_pcMyCamera == nullptr)
    {
        return;
    }

    // 假设只有一个相机，直接打开第一个设备
    int nIndex = 0;
    nRet = m_pcMyCamera->Open(m_stDevList.pDeviceInfo[nIndex]);
    //    qDebug() << "Connect:" << nRet;
    if (MV_OK != nRet)
    {
        delete m_pcMyCamera;
        m_pcMyCamera = nullptr;
        QMessageBox::warning(this, "警告", "打开设备失败！");
        return;
    }
    else
    {
        ui->statusLabel_2->setText("相机已打开");
        ui->statusLabel_2->setStyleSheet("QLabel{color:#2ecc71; font-weight:bold;}");
        QMessageBox::information(this, "提示", "相机打开成功！");
    }

    // 设置为触发模式
    m_pcMyCamera->SetEnumValue("TriggerMode", 1);
    // 设置触发源为编码器触发
    m_pcMyCamera->SetEnumValue("TriggerSource", 0);
    // 设置默认曝光时间
    m_pcMyCamera->SetFloatValue("ExposureTime", 500);
    m_pcMyCamera->SetFloatValue("TriggerDelay", 0);
    // 开启相机采集
    m_pcMyCamera->RegisterImageCallBack();
    m_pcMyCamera->StartGrabbing();
    //        connect(cameraThread,&CameraThread::threaderror,this,&Widget::onthreaderrormessage);

    myThread->getCameraPtr(m_pcMyCamera);
    myThread->getImagePtr(myImage);

    m_bOpenDevice = true;
}

void Widget::on_plcbtn_clicked()
{
    j=1;
    ui->image_undetected->clear();
    ui->imagenum->clear();
    ui->ngnum->clear();
    ui->speedLabel->clear();
    ngImages=0;
    totalImages=0;

    if (!m_bOpenDevice)
    {
        QMessageBox::warning(this, "警告", "采集失败,请打开设备！");
        return;
    }

    if (!isCollecting)
    {
        // 显示状态信息
        ui->statusLabel_2->setText("正在进行外部触发采集...");
        // 更改按钮文本
        ui->plcbtn->setText("停止运行");

        // 设置为触发沿触发模式
        try {
            m_pcMyCamera->SetEnumValue("TriggerSource", 0);
        } catch (...) {
            QMessageBox::warning(this, "错误", "设置相机触发源失败！");
            ui->plcbtn->setText("触发采集");
            return;
        }

        // 安全地清理之前的线程
        if (cameraThread != nullptr)
        {
            qDebug() << "Cleaning up previous camera thread...";

            // 断开所有信号槽连接
            disconnect(cameraThread, nullptr, this, nullptr);
            disconnect(this, nullptr, cameraThread, nullptr);

            if (cameraThread->isRunning())
            {
                qDebug() << "Previous camera thread is still running, stopping it...";
                cameraThread->requestStop();

                if (!cameraThread->wait(3000)) // 等待最多3秒
                {
                    qDebug() << "Force terminating previous camera thread...";
                    cameraThread->terminate();
                    cameraThread->wait();
                }
            }

            cameraThread->deleteLater();
            cameraThread = nullptr;

            // 等待一下确保清理完成
            QCoreApplication::processEvents();
            qDebug() << "Previous thread cleaned up";
        }

        // 创建新的相机线程
        cameraThread = new CameraThread(this, m_pcMyCamera);

        // 使用队列连接确保线程安全
        connect(this, &Widget::rotate, cameraThread, &CameraThread::receiveangle1, Qt::QueuedConnection);
        connect(cameraThread, &CameraThread::signal_cleanlabel, this, &Widget::slot_clearResultLabel, Qt::QueuedConnection);
        connect(cameraThread, &CameraThread::signal_messImage, this, &Widget::slot_displayAndDetect, Qt::QueuedConnection);

        // 连接检测信号 - 使用队列连接
        connect(cameraThread, &CameraThread::signal_sendForDetection, this,
                [this](cv::Mat* img, cv::Rect2d rect) {
            // 在主线程中执行检测
            if (img && !img->empty()) {
                this->slot_readAndDetect5(img, rect);
            }
        }, Qt::QueuedConnection);

        emit rotate(angle);

        QString text = ui->lineEdit_4->text(); // 延时
        emit sendDataTo(text);

        // 启动线程
        cameraThread->start();

        // 检查线程是否启动成功
        if (cameraThread->wait(100)) { // 等待100ms
            if (!cameraThread->isRunning()) {
                QMessageBox::warning(this, "错误", "相机线程启动失败！");
                ui->plcbtn->setText("触发采集");
                return;
            }
        }

        qDebug() << "Camera thread started successfully";
        isCollecting = true;
    }
    else
    {
        // 停止采集
        ui->statusLabel_2->setText("正在停止采集...");
        ui->plcbtn->setText("触发采集");

        // 停止相机线程
        if (cameraThread != nullptr)
        {
            qDebug() << "Stopping camera thread...";

            // 先断开信号槽连接，防止析构过程中的信号发射
            disconnect(cameraThread, nullptr, this, nullptr);
            disconnect(this, nullptr, cameraThread, nullptr);

            cameraThread->requestStop();

            // 等待线程结束
            if (!cameraThread->wait(5000)) // 等待最多5秒
            {
                qDebug() << "Camera thread did not stop gracefully, force terminating...";
                cameraThread->terminate();
                cameraThread->wait();
            }

            cameraThread->deleteLater();
            cameraThread = nullptr;
            qDebug() << "Camera thread stopped and scheduled for deletion";
        }

        // 关闭相机设备
        if (m_pcMyCamera)
        {
            try {
                m_pcMyCamera->Close();
                delete m_pcMyCamera;
                m_pcMyCamera = NULL;
                m_bOpenDevice = false;
            } catch (...) {
                qDebug() << "Exception when closing camera";
            }
        }

        on_HandwareDetect_clicked();
        isCollecting = false;
        ui->statusLabel_2->setText("采集已停止");

        // 处理待处理的事件
        QCoreApplication::processEvents();
    }
}

void Widget::onThreadFinished()
{
    // 线程完成时的处理
    qDebug() << "Camera thread finished";
    if (cameraThread)
    {
        delete cameraThread;
        cameraThread = nullptr;
    }
}

void Widget::on_CloseCamera_clicked()
{
    if (myThread->isRunning())
    {
        myThread->requestInterruption();
        myThread->wait();
        myThread->stop();
    }
    if (m_pcMyCamera)
    {
        m_pcMyCamera->Close();
        delete m_pcMyCamera;
        m_pcMyCamera = NULL;
        m_bOpenDevice = false;
    }
    // 清空文本并将文本置0
    ui->resultlabel->clear();
    imageLabel->clear();
    ui->image_undetected->clear();
    ui->imagenum->clear();
    ui->ngnum->clear();
    ui->speedLabel->clear();
    ngImages = 0;
    totalImages = 0;
    //    qDebug()<<"totaltime"<<totalTime<<"s";
    //    totalTime=0;
    // 标记相机关闭状态
    m_bOpenDevice = false;
    ui->statusLabel_2->setText("相机已关闭");
    ui->statusLabel_2->setStyleSheet("QLabel{color:#e74c3c; font-weight:bold;}");
}

void Widget::onImageReady(Mat *image)
{

    qDebug() << "single ReadBuffer:" << m_pcMyCamera->ReadBuffer(*image);
    // 显示图像并识别结果
    slot_displayAndDetect(image);
    // readAndDetect(image);
}

void Widget::on_VideoShoot_clicked()
{
    if (!m_bOpenDevice)
    {
        QMessageBox::warning(this, "警告", "采集失败,请打开设备！");
        return;
    }
    std::unique_ptr<Mat> image = make_unique<Mat>();
    // 设置为软触发模式
    m_pcMyCamera->SetEnumValue("TriggerSource", 7);
    // 发送软触发
    m_pcMyCamera->CommandExecute("TriggerSoftware");
    // 读取Mat格式的图像
    *image = m_pcMyCamera->GetImage();
    if (ui->comboBox_2->currentIndex() == 1)
    {
        // 在图像处理位置（如MyThread::run()中）添加：
        cv::Mat rotatedImg;
        // 顺时针旋转90°
        cv::rotate(*image, rotatedImg, cv::ROTATE_90_CLOCKWISE);
        // 替换原图像指针
        *image = rotatedImg;
    }
    else if (ui->comboBox_2->currentIndex() == 2)
    {
        // 在图像处理位置（如MyThread::run()中）添加：
        cv::Mat rotatedImg;
        // 逆时针旋转90°
        cv::rotate(*image, rotatedImg, cv::ROTATE_90_COUNTERCLOCKWISE);
        // 替换原图像指针
        *image = rotatedImg;
    }
    else if (ui->comboBox_2->currentIndex() == 3)
    {
        // 在图像处理位置（如MyThread::run()中）添加：
        cv::Mat rotatedImg;
        // 旋转180°
        cv::rotate(*image, rotatedImg, cv::ROTATE_180);
        // 替换原图像指针
        *image = rotatedImg;
    }
    // 显示图像并识别结果
    first = true;
    slot_displayAndDetect(image.release());
}

void Widget::on_ReShoot_clicked() // 连续识别
{

    if (!m_bOpenDevice)
    {
        QMessageBox::warning(this, "警告", "采集失败,请打开设备！");
        return;
    }
    int number = ui->lineEdit_yuzhi->text().toDouble();
    emit ssim(number);

    QString text = ui->lineEdit_4->text(); // 延时
    emit sendDataTo(text);

    // 设置为软触发模式
    m_pcMyCamera->SetEnumValue("TriggerSource", 7);
    //    QMessageBox::warning(this,"提示", "先画识别框再画定位框！画完请不要关闭弹出窗口");
    if (!m_bOpenDevice)
    {
        QMessageBox::warning(this, "警告", "请先打开相机！");
        return;
    }

    if (!myThread->isRunning())
    {
        myThread->start();
    }
}

void Widget::onSpinBoxValueChanged(int value)
{
    // 将新的曝光值保存起来
    exposureValue = value;
}

void Widget::showscreen()
{
    // 读取ini文件，修改界面名称
    QSettings *configIniRead = new QSettings("D:\\SystemInifiles\\ConfigName.ini", QSettings::IniFormat);
    configIniRead->setIniCodec("GBK");

    delete configIniRead;

    setWindowIcon(QIcon(":/2.png"));
    setWindowTitle(tr("识别系统"));
    this->show();
}

void Widget::on_sureButton_clicked()
{
    if (m_bOpenDevice == false)
    {
        QMessageBox::warning(this, "警告", "未打开相机，无法设置曝光！");
        return;
    }
    else
    {
        // 从SpinBox获取新的曝光值
        int exposureValue = ui->spinBox->value();
        // 设置相机曝光值
        qDebug() << "SetExposureTime:" << m_pcMyCamera->SetFloatValue("ExposureTime", exposureValue);
    }
}

void Widget::on_Saveimage_clicked()
{

    QString filePath = QFileDialog::getOpenFileName(
                nullptr,
                "选择模板图像",
                "C:/Users/Administrator/Desktop/",
                "Image Files (*.jpg *.jpeg *.png *.bmp *.tiff)");

    if (filePath.isEmpty())
    {
        return;
    }

    // 加载选中的图像
    templateImg = cv::imread(
                filePath.toLocal8Bit().constData(),
                cv::IMREAD_GRAYSCALE);

    // 检查图像是否加载成功
    if (templateImg.empty())
    {
        qDebug() << "图像加载失败：" << filePath;
        return;
    }
}

void Widget::on_ConnectpushButton_clicked()
{
    QByteArray ad(ui->lineEdit->text().toUtf8());
    Address = ad.data();
    //    Rack = ui->lineEdit_2->text().toInt();
    //    Slot = ui->lineEdit_3->text().toInt();
    int tmp = client->ConnectTo(Address, 0, 1);

    if (tmp == 0)
    {
        QMessageBox::information(this, "success", "PLC连接成功");
    }
    else
    {
        QMessageBox::critical(this, "error", "PLC连接失败");
    }
}

void Widget::on_DisconnectpushButton_clicked()
{
    int tmp = client->Disconnect();

    if (tmp == 0)
    {
        QMessageBox::information(this, "success", "PLC断开成功");
    }
    else
    {
        QMessageBox::critical(this, "error", "PLC断开失败");
    }
}

void Widget::on_WriteVDpushButton_clicked()
{
    if (!client->Connected())
    { // 未连接则不执行
        //        QMessageBox::warning(this, "提示", "PLC未连接！");
        return;
    }

    uint32_t value = ui->lineEdit_6->text().toUInt(); // 从用户界面获取DWORD值

    byte v_data[4] = {0}; // Buffer to hold the data to write to PLC

    // 大小端调换
    v_data[3] = (unsigned char)(0xFF & value);
    v_data[2] = (unsigned char)((0xFF00 & value) >> 8);
    v_data[1] = (unsigned char)((0xFF0000 & value) >> 16);
    v_data[0] = (unsigned char)((0xFF000000 & value) >> 24);

    // 写入VD924位置
    int tmp = client->WriteArea(S7AreaDB, 1, 924, 4, S7WLDWord, v_data); // 使用S7WLByte确保只写入4个字节
    if (tmp != 0)
    {
        QMessageBox::warning(this, "error", "设置失败");
    }
    else
    {
        QMessageBox::information(this, "success", "设置成功");
        qDebug() << "paizhaoshijian" << tmp;
    }
}

void Widget::on_WriteVDpushButton_2_clicked()
{
    if (!client->Connected())
    { // 未连接则不执行
        //        QMessageBox::warning(this, "提示", "PLC未连接！");
        return;
    }

    uint32_t value2 = ui->lineEdit_7->text().toUInt(); // 从用户界面获取DWORD值

    byte delay_data[4] = {0}; // Buffer to hold the data to write to PLC

    // 大小端调换
    delay_data[3] = (unsigned char)(0xFF & value2);
    delay_data[2] = (unsigned char)((0xFF00 & value2) >> 8);
    delay_data[1] = (unsigned char)((0xFF0000 & value2) >> 16);
    delay_data[0] = (unsigned char)((0xFF000000 & value2) >> 24);

    // 写入VD920位置
    int tmp2 = client->WriteArea(S7AreaDB, 1, 920, 4, S7WLDWord, delay_data); // 使用S7WLByte确保只写入4个字节
    if (tmp2 != 0)
    {
        QMessageBox::warning(this, "error", "设置失败");
    }
    else
    {
        QMessageBox::information(this, "success", "设置成功");
    }
}

void Widget::on_WriteVDpushButton_3_clicked()
{
    if (!client->Connected())
    { // 未连接则不执行
        //        QMessageBox::warning(this, "提示", "PLC未连接！");
        return;
    }

    uint16_t value4 = ui->lineEdit_8->text().toUInt(); // 从用户界面获取WORD值

    byte delay_time[2] = {0}; // Buffer to hold the data to write to PLC

    // 大小端调换
    delay_time[1] = (unsigned char)(0xFF & value4);
    delay_time[0] = (unsigned char)((0xFF00 & value4) >> 8);

    // 写入VW980位置，写入2个字节
    int tmp4 = client->WriteArea(S7AreaDB, 1, 980, 2, S7WLWord, delay_time); // 使用S7WLWord确保只写入2个字节
    if (tmp4 != 0)
    {
        QMessageBox::warning(this, "error", "设置失败");
    }
    else
    {
        QMessageBox::information(this, "success", "设置成功");
    }
}

void Widget::on_pushButton_8_clicked()
{
    if (!client->Connected())
    { // 未连接则不执行
        //        QMessageBox::warning(this, "提示", "PLC未连接！");
        return;
    }

    uint16_t value5 = ui->lineEdit_20->text().toUInt(); // 从用户界面获取WORD值

    byte pz_time[2] = {0}; // Buffer to hold the data to write to PLC

    // 大小端调换
    pz_time[1] = (unsigned char)(0xFF & value5);
    pz_time[0] = (unsigned char)((0xFF00 & value5) >> 8);

    // 写入VW980位置，写入2个字节
    int tmp4 = client->WriteArea(S7AreaDB, 1, 982, 2, S7WLWord, pz_time); // 使用S7WLWord确保只写入2个字节
    if (tmp4 != 0)
    {
        QMessageBox::warning(this, "error", "设置失败");
    }
    else
    {
        QMessageBox::information(this, "success", "设置成功");
    }
}

QImage Widget::cvMatToQImage(const cv::Mat &mat)
{
    if (mat.type() == CV_8UC1)
    {
        QImage image(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_Grayscale8);
        return image.copy();
    }
    else if (mat.type() == CV_8UC3)
    {
        QImage image(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_RGB888);
        return image.rgbSwapped();
    }
    else if (mat.type() == CV_8UC4)
    {
        QImage image(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_ARGB32);
        return image.copy();
    }
    else
    {
        qDebug() << "ERROR: Mat could not be converted to QImage.";
        return QImage();
    }
}

void Widget::on_cancel_clicked()
{
    detectedRects.clear();
    selectionRect1 = QRect();
    imageLabel->clearGreenRects();
    imageLabel->setColor(1);
    if (myThread)
    {
        myThread->stop();
    }
    if (cameraThread)
    {
        cameraThread->forceStop();
    }
    imageLabel->update();
    first = false;
    bool ok;
    x = 1;
    imageLabel->clearSelection();
    j = 1;
    judge = false;
    ui->resultlabel->clear();
    imageLabel->clear();
    ui->image_undetected->clear();
    ui->imagenum->clear();
    ui->ngnum->clear();
    ui->speedLabel->clear();
    ngImages = 0;
    totalImages = 0;
    //    qDebug()<<"totaltime"<<totalTime<<"s";
    //    totalTime=0;
    digitTemplates.clear(); // 清空容器中的所有元素
}

void Widget::on_textsure_btn_clicked()
{

    QMessageBox::information(this, "提示", "目标字符设置成功");
    //   }
}

Mat *Widget::QImageToMat(const QImage &image)
{
    cv::Mat *mat = nullptr;
    if (image.isNull())
    {
        qWarning() << "QImage is null";
        return nullptr;
    }

    qDebug() << "QImage format:" << image.format();
    switch (image.format())
    {
    case QImage::Format_RGB32:
    {
        mat = new cv::Mat(image.height(), image.width(), CV_8UC4,
                          const_cast<uchar *>(image.bits()), image.bytesPerLine());
        cv::cvtColor(*mat, *mat, cv::COLOR_BGRA2BGR);
        break;
    }
    case QImage::Format_ARGB32:
    {
        mat = new cv::Mat(image.height(), image.width(), CV_8UC4,
                          const_cast<uchar *>(image.bits()), image.bytesPerLine());
        cv::cvtColor(*mat, *mat, cv::COLOR_BGRA2BGR); // 转换颜色顺序
        break;
    }
    case QImage::Format_RGB888:
    {
        mat = new cv::Mat(image.height(), image.width(), CV_8UC3,
                          const_cast<uchar *>(image.bits()), image.bytesPerLine());
        cv::cvtColor(*mat, *mat, cv::COLOR_RGB2BGR); // 转换颜色顺序
        break;
    }
    case QImage::Format_Grayscale8:
    {
        mat = new cv::Mat(image.height(), image.width(), CV_8UC1,
                          const_cast<uchar *>(image.bits()), image.bytesPerLine());
        cv::cvtColor(*mat, *mat, cv::COLOR_RGB2BGR);
        break;
    }
    default:
    {
        qWarning() << "QImage format not handled in switch:" << image.format();
        break;
    }
    }
    if (!mat || mat->empty())
    {
        qWarning() << "Failed to convert QImage to cv::Mat";
        return nullptr;
    }
    return mat;
}

void Widget::on_delayButton_clicked()
{
    QString text = ui->lineEdit_4->text();
    emit sendDataTo(text);
    QMessageBox::information(this, "提示", "相机延时设置成功");
}

void Widget::slot_clearResultLabel()
{
    allResults = "";
}

void Widget::closeEvent(QCloseEvent *event)
{
    cv::destroyAllWindows();
    // 窗口关闭时保存设置
    saveSettings();
    event->accept();
}

void Widget::on_judge_clicked()
{
    judge = true;
    emit judgenumber();
    ui->imagenum->clear();
    ui->ngnum->clear();
    ui->speedLabel->clear();
    ngImages = 0;
    totalImages = 0;
    //    qDebug()<<"totaltime"<<totalTime<<"s";
    //    totalTime=0;
}

bool Widget::isDigitNumber(const std::string &str)
{

    regex pattern("^\\d{4}$"); // 匹配4位数字的正则表达式
    return regex_match(str, pattern);
}

bool Widget::isChineseChar(unsigned char c)
{
    return (c & 0x80) != 0;
}

bool Widget::isAlnumOrChinese(char c)
{
    return std::isalnum(static_cast<unsigned char>(c)) || isChineseChar(static_cast<unsigned char>(c));
}

void Widget::on_plcmodebtn_clicked()
{
    PLCmode = ui->comboBox_3->currentIndex();
    if (!client->Connected())
    { // 未连接则不执行
        QMessageBox::warning(this, "警告", "PLC未连接！");
        return;
    }

    if (PLCmode == 0)
    {
        uint8_t value = 0;

        byte mode_data[1] = {0}; // Buffer to hold the data to write to PLC

        // 设置要写入的字节
        mode_data[0] = (unsigned char)(0xFF & value);

        // 写入DB1的1032位置，写入1个字节
        int tmp2 = client->WriteArea(S7AreaDB, 1, 1032, 1, S7WLByte, mode_data); // 使用S7WLByte确保只写入1个字节
        QMessageBox::information(this, "提示", "连续模式设置成功");
    }
    else if (PLCmode == 1)
    {
        uint8_t value = 1;

        byte mode_data[1] = {0}; // Buffer to hold the data to write to PLC

        // 设置要写入的字节
        mode_data[0] = (unsigned char)(0xFF & value);

        // 写入DB1的1032位置，写入1个字节
        int tmp2 = client->WriteArea(S7AreaDB, 1, 1032, 1, S7WLByte, mode_data); // 使用S7WLByte确保只写入1个字节
        QMessageBox::information(this, "提示", "间歇模式设置成功");
    }
}

void Widget::on_eliminatebutton_clicked()
{
    wrongindex = ui->lineEdit_12->text().toInt();
    QMessageBox::information(this, "提示", "剔除位置设置成功");
}

Mat Widget::drawRoi(Mat img)
{
    cv::namedWindow("Image");
    cv::setMouseCallback("Image", drawRectangle);

    while (true)
    {
        // 显示图像
        cv::imshow("Image", img);

        // 绘制矩形框
        if (pt1 != cv::Point(0, 0) && pt2 != cv::Point(0, 0))
        {
            cv::rectangle(img, pt1, pt2, cv::Scalar(0, 255, 0), 2);
        }

        // 等待键盘事件
        char key = static_cast<char>(cv::waitKey(20));
        if (key == 27 || key == 'q' || key == 'Q')
        { // 按ESC或Q退出
            break;
        }
        else if (key == 's' || key == 'S')
        { // 按S保存框中的图像
            // 对坐标进行微调，去除框上的像素
            cv::Rect adjustedRect(pt1.x + 2, pt1.y + 2, pt2.x - pt1.x - 4, pt2.y - pt1.y - 4);
            roi1 = img(adjustedRect);
            // 保存框中的图像
            cv::imwrite("D:\\software\\QT\\project\\mobanpipei1\\image\\templeroi.png", roi1);
            std::cout << "ROI saved as 'templeroi.png'" << std::endl;
            cv::destroyWindow("Image");
            break;
        }
    }
    return roi1;
}

// 鼠标回调函数
void Widget::drawRectangle(int event, int x, int y, int flags, void *param)
{
    if (event == cv::EVENT_LBUTTONDOWN)
    {
        // 鼠标左键按下，记录起始点
        pt1 = cv::Point(x, y);
        pt2 = pt1; // 初始化结束点与起始点相同
    }
    else if (event == cv::EVENT_LBUTTONUP)
    {
        // 鼠标左键释放，记录结束点
        pt2 = cv::Point(x, y);
    }
}

void Widget::saveImage2(QString format, QString savePath)
{
    // 1. 检查相机对象是否有效
    if (!m_pcMyCamera)
    {
        QMessageBox::warning(this, "警告", "保存失败，相机对象无效！");
        return;
    }

    // 2. 获取图像
    Mat processedImage = m_pcMyCamera->GetImage();

    // 3. 检查图像是否有效
    if (processedImage.empty())
    {
        QMessageBox::warning(this, "警告", "保存失败，未采集到有效图像！");
        return;
    }

    // 4. 处理格式字符串
    if (format.startsWith("."))
    {
        format = format.mid(1);
    }

    // 如果格式为空，使用默认格式
    if (format.isEmpty())
    {
        format = "png";
    }

    // 5. 确保目录存在
    QDir dir;
    if (!dir.mkpath(savePath))
    {
        qDebug() << "目录创建失败！路径：" << savePath;
        QMessageBox::warning(this, "警告", "保存失败，无法创建目录！");
        return;
    }

    // 6. 确保路径以斜杠结尾
    if (!savePath.endsWith("/") && !savePath.endsWith("\\"))
    {
        savePath += "/";
    }

    // 7. 生成文件名
    QString curDate = QDateTime::currentDateTime().toString("yyyyMMdd-hhmmss-zzz");
    QString saveName = savePath + curDate + "." + format;

    // 8. 转换图像格式
    QImage qImage;
    if (processedImage.channels() == 3)
    {
        cv::Mat rgbImage;
        cv::cvtColor(processedImage, rgbImage, cv::COLOR_BGR2RGB);
        qImage = QImage(rgbImage.data, rgbImage.cols, rgbImage.rows,
                        static_cast<int>(rgbImage.step), QImage::Format_RGB888)
                .copy();
    }
    else if (processedImage.channels() == 1)
    {
        qImage = QImage(processedImage.data, processedImage.cols, processedImage.rows,
                        static_cast<int>(processedImage.step), QImage::Format_Grayscale8)
                .copy();
    }
    else
    {
        QMessageBox::warning(this, "警告", "不支持的图像通道数！");
        return;
    }

    // 9. 保存图像
    qImage.save(saveName, format.toUpper().toStdString().c_str());
}

void Widget::on_pushButton_3_clicked()
{
    int number = ui->lineEdit_yuzhi->text().toDouble();
    emit ssim(number);
    QMessageBox::information(this, "提示", "阈值设置成功");
}

void Widget::on_pushButton_5_clicked()
{
    // 1. 检查设备是否打开
    if (!m_bOpenDevice)
    {
        QMessageBox::warning(this, "警告", "保存失败,请先打开设备！");
        return;
    }

    // 2. 获取保存路径
    QString fileName = QFileDialog::getSaveFileName(this, "save image",
                                                    "C:/Users/Administrator/Desktop/", "JPEG Files (*.jpg);;PNG Files (*.png)");

    if (fileName.isEmpty())
    {
        QMessageBox::information(this, "提示", "未选择保存文件！");
        return;
    }

    // 3. 检查相机对象
    if (!m_pcMyCamera)
    {
        QMessageBox::warning(this, "警告", "保存失败，相机对象无效！");
        return;
    }

    try
    {
        // 4. 配置相机为软触发模式并触发
        m_pcMyCamera->SetEnumValue("TriggerSource", 7);
        m_pcMyCamera->CommandExecute("TriggerSoftware");

        // 5. 获取图像
        Mat capturedImage = m_pcMyCamera->GetImage();

        if (capturedImage.empty())
        {
            QMessageBox::warning(this, "警告", "保存失败，未采集到有效图像！");
            return;
        }

        // 6. 应用旋转（如果需要）
        Mat processedImage = capturedImage;
        if (ui->comboBox_2->currentIndex() == 1)
        {
            cv::rotate(capturedImage, processedImage, cv::ROTATE_90_CLOCKWISE);
        }
        else if (ui->comboBox_2->currentIndex() == 2)
        {
            cv::rotate(capturedImage, processedImage, cv::ROTATE_90_COUNTERCLOCKWISE);
        }
        else if (ui->comboBox_2->currentIndex() == 3)
        {
            cv::rotate(capturedImage, processedImage, cv::ROTATE_180);
        }

        // 7. 转换并保存图像
        QImage qImage;
        if (processedImage.channels() == 3)
        {
            cv::Mat rgbImage;
            cv::cvtColor(processedImage, rgbImage, cv::COLOR_BGR2RGB);
            qImage = QImage(rgbImage.data, rgbImage.cols, rgbImage.rows,
                            static_cast<int>(rgbImage.step), QImage::Format_RGB888)
                    .copy();
        }
        else if (processedImage.channels() == 1)
        {
            qImage = QImage(processedImage.data, processedImage.cols, processedImage.rows,
                            static_cast<int>(processedImage.step), QImage::Format_Grayscale8)
                    .copy();
        }
        else
        {
            QMessageBox::warning(this, "警告", "不支持的图像通道数！");
            return;
        }

        // 8. 保存文件
        if (qImage.save(fileName))
        {
            qDebug() << "图像保存成功：" << fileName;
            QMessageBox::information(this, "提示", "图像保存成功！\n" + fileName);
        }
        else
        {
            qDebug() << "图像保存失败：" << fileName;
            QMessageBox::warning(this, "警告", "图像保存失败！");
        }
    }
    catch (const std::exception &e)
    {
        QMessageBox::warning(this, "警告", QString("相机操作失败：%1").arg(e.what()));
        return;
    }
}

void Widget::on_pushButton_4_clicked()
{

    QString filePath = QFileDialog::getOpenFileName(
                nullptr,
                "选择模板图像",
                "C:/Users/Administrator/Desktop/",
                "Image Files (*.jpg *.jpeg *.png *.bmp *.tiff)");

    if (filePath.isEmpty())
    {
        return;
    }

    // 加载选中的图像
    templateImg = cv::imread(
                filePath.toLocal8Bit().constData(),
                cv::IMREAD_GRAYSCALE);

    // 检查图像是否加载成功
    if (templateImg.empty())
    {
        qDebug() << "图像加载失败：" << filePath;
        return;
    }
}

void Widget::on_pushButton_6_clicked()
{
    // 1. 打开文件夹选择对话框
    selectedDir = QFileDialog::getExistingDirectory(
                this,                     // 父窗口指针
                "选择目标文件夹",         // 对话框标题
                "C:/",                    // 初始目录（可自定义）
                QFileDialog::ShowDirsOnly // 只显示目录
                );
    qDebug() << " save file path:" << selectedDir;
}

void Widget::on_pushButton_7_clicked() // 录制视频
{
    if (!isRecording)
    {
        // ========== 开始录制 ==========

        if (!m_bOpenDevice)
        {
            QMessageBox::warning(this, "警告", "请先打开设备！");
            return;
        }

        QString fileName = QFileDialog::getSaveFileName(
                    this,
                    "保存视频",
                    "C:/Users/Administrator/Desktop/video_" +
                    QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss") + ".avi",
                    "AVI Files (*.avi);;MP4 Files (*.mp4)");

        if (fileName.isEmpty())
        {
            QMessageBox::information(this, "提示", "未选择保存文件！");
            return;
        }

        videoFilePath = fileName;
        isRecording = true;
        videoThreadRunning = true;

        // 清空队列
        {
            std::lock_guard<std::mutex> lock(queueMutex); //
            while (!frameQueue.empty())
                frameQueue.pop();
        }

        // 启动异步写入线程
        videoThread = QThread::create([this, fileName]()
        {

            cv::VideoWriter writer;
            bool writerOpened = false;
            int frameCount = 0;

            qDebug() << "thread started";

            while (videoThreadRunning || !frameQueue.empty())
            {
                cv::Mat frame;

                // 从队列取帧
                {
                    std::lock_guard<std::mutex> lock(queueMutex);  // ✅ 改用 std::lock_guard
                    if (!frameQueue.empty())
                    {
                        frame = frameQueue.front();
                        frameQueue.pop();
                    }
                }

                if (!frame.empty())
                {
                    // 第一帧时初始化 VideoWriter
                    if (!writerOpened)
                    {
                        int fourcc;
                        if (fileName.endsWith(".mp4", Qt::CaseInsensitive))
                        {
                            fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
                        }
                        else
                        {
                            fourcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
                        }

                        writer.open(fileName.toStdString(), fourcc, 60.0,
                                    cv::Size(frame.cols, frame.rows), true);//设置录制视频的帧数

                        if (writer.isOpened())
                        {
                            writerOpened = true;
                            qDebug() << "VideoWriter initial successful";
                        }
                        else
                        {
                            qDebug() << "VideoWriter initial failed！";
                            break;
                        }
                    }

                    // 写入帧
                    if (writerOpened)
                    {
                        writer.write(frame);
                        frameCount++;

                        if (frameCount % 30 == 0)
                        {
                            qDebug() << "wrote" << frameCount << "frame";
                        }
                    }
                }
                else
                {
                    QThread::msleep(10);
                }
            }

            if (writerOpened)
            {
                writer.release();
            }

            qDebug() << "completed,total frame" << frameCount; });

        videoThread->start();

        ui->pushButton_7->setText("停止录制");
        ui->pushButton_7->setStyleSheet("background-color: red; color: white;");

        qDebug() << "开始录制视频：" << fileName;
    }
    else
    {
        // ========== 停止录制 ==========

        isRecording = false;
        videoThreadRunning = false;

        if (videoThread)
        {
            videoThread->wait(3000);
            delete videoThread;
            videoThread = nullptr;
        }

        ui->pushButton_7->setText("开始录制");
        ui->pushButton_7->setStyleSheet("");

        qDebug() << "stop recording video：" << videoFilePath;
        QMessageBox::information(this, "提示",
                                 "视频保存成功！\n" + videoFilePath);
    }
}

void Widget::on_cut_cancelButton_2_clicked()
{
    totalImages = 0;
    ngImages = 0;
    ui->ngnum->setText(QString("%1").arg(ngImages));
    ui->imagenum->setText(QString("%1").arg(totalImages));
}

void Widget::on_cut_cancelButton_3_clicked()
{
    ngImages = 0;
    ui->ngnum->setText(QString("%1").arg(ngImages));
}

void Widget::on_pushButton_9_clicked()
{
    // 获取当前组合框的索引，并转换为角度值
    int index = ui->comboBox_2->currentIndex();
    switch (index)
    {
    case 1:
        angle = 1;
        break;
    case 2:
        angle = 2;
        break;
    case 3:
        angle = 3;
        break;
    default:
        angle = 0;
    }
    emit rotate(angle);
    QMessageBox::information(this, "提示", "旋转角度设置成功");
}

void Widget::loadSettings()
{
    QSettings settings("YourCompany", "YourApplication");

    // 只在配置中存在值时才覆盖当前值
    if (settings.contains("lineEdit_6_value"))
        ui->lineEdit_6->setText(settings.value("lineEdit_6_value").toString());

    if (settings.contains("lineEdit_21_value"))
        ui->lineEdit_21->setText(settings.value("lineEdit_21_value").toString());

    if (settings.contains("lineEdit_7_value"))
        ui->lineEdit_7->setText(settings.value("lineEdit_7_value").toString());

    if (settings.contains("lineEdit_8_value"))
        ui->lineEdit_8->setText(settings.value("lineEdit_8_value").toString());

    if (settings.contains("lineEdit_20_value"))
        ui->lineEdit_20->setText(settings.value("lineEdit_20_value").toString());

    if (settings.contains("lineEdit_12_value"))
        ui->lineEdit_12->setText(settings.value("lineEdit_12_value").toString());

    if (settings.contains("lineEdit_4_value"))
        ui->lineEdit_4->setText(settings.value("lineEdit_4_value").toString());

    if (settings.contains("lineEdit_14_value"))
        ui->lineEdit_14->setText(settings.value("lineEdit_14_value").toString());

    if (settings.contains("lineEdit_yuzhi_value"))
        ui->lineEdit_yuzhi->setText(settings.value("lineEdit_yuzhi_value").toString());

    if (settings.contains("minarea_value"))
        ui->minarea->setText(settings.value("minarea_value").toString());

    if (settings.contains("circularityThresh_value"))
        ui->circularityThresh->setText(settings.value("circularityThresh_value").toString());

    if (settings.contains("areaRatioThresh_value"))
        ui->areaRatioThresh->setText(settings.value("areaRatioThresh_value").toString());

    if (settings.contains("axisRatioMin_value"))
        ui->axisRatioMin->setText(settings.value("axisRatioMin_value").toString());

    if (settings.contains("axisRatioMax_value"))
        ui->axisRatioMax->setText(settings.value("axisRatioMax_value").toString());

    if (settings.contains("HSV1_value"))
        ui->lineEdit_5->setText(settings.value("HSV1_value").toString());

    if (settings.contains("HSV2_value"))
        ui->lineEdit_9->setText(settings.value("HSV2_value").toString());

    if (settings.contains("HSV3_value"))
        ui->lineEdit_10->setText(settings.value("HSV3_value").toString());

    if (settings.contains("confidence_value"))
        ui->lineEdit_9->setText(settings.value("confidence_value").toString());

    if (settings.contains("iou_value"))
        ui->lineEdit_10->setText(settings.value("iou_value").toString());

    if (settings.contains("comboBox_2_value"))
    {
        QString value = settings.value("comboBox_2_value").toString();
        int index = ui->comboBox_2->findText(value);
        if (index >= 0)
            ui->comboBox_2->setCurrentIndex(index);
    }

    if (settings.contains("comboBox_3_value"))
    {
        QString value1 = settings.value("comboBox_3_value").toString();
        int index = ui->comboBox_3->findText(value1);
        if (index >= 0)
            ui->comboBox_3->setCurrentIndex(index);
    }

    if (settings.contains("comboBox_4_value"))
    {
        QString value1 = settings.value("comboBox_4_value").toString();
        int index = ui->comboBox_3->findText(value1);
        if (index >= 0)
            ui->comboBox_3->setCurrentIndex(index);
    }
}

void Widget::saveSettings()
{
    QSettings settings("YourCompany", "YourApplication");

    // 保存各个lineEdit的值
    settings.setValue("lineEdit_6_value", ui->lineEdit_6->text());
    settings.setValue("lineEdit_7_value", ui->lineEdit_7->text());
    settings.setValue("lineEdit_8_value", ui->lineEdit_8->text());
    settings.setValue("lineEdit_20_value", ui->lineEdit_20->text());
    settings.setValue("lineEdit_12_value", ui->lineEdit_12->text());
    settings.setValue("lineEdit_4_value", ui->lineEdit_4->text());
    settings.setValue("lineEdit_14_value", ui->lineEdit_14->text());
    settings.setValue("lineEdit_21_value", ui->lineEdit_21->text());
    settings.setValue("lineEdit_yuzhi_value", ui->lineEdit_yuzhi->text());
    settings.setValue("comboBox_2_value", ui->comboBox_2->currentText());
    settings.setValue("comboBox_3_value", ui->comboBox_3->currentText());
    settings.setValue("comboBox_4_value", ui->comboBox_4->currentText());
    settings.setValue("minarea_value", ui->minarea->text());
    settings.setValue("circularityThresh_value", ui->circularityThresh->text());
    settings.setValue("axisRatioMin_value", ui->axisRatioMin->text());
    settings.setValue("axisRatioMax_value", ui->axisRatioMax->text());
    settings.setValue("HSV1_value", ui->lineEdit_5->text());
    settings.setValue("HSV2_value", ui->lineEdit_9->text());
    settings.setValue("HSV3_value", ui->lineEdit_10->text());
    settings.setValue("confidence_value", ui->lineEdit_11->text());
    settings.setValue("iou_value", ui->lineEdit_15->text());

}

void Widget::setupDefaultValues()
{
    // 设置各个lineEdit的默认值
    ui->lineEdit_6->setText("50");
    ui->lineEdit_7->setText("300");
    ui->lineEdit_8->setText("500");
    ui->lineEdit_20->setText("500");
    ui->lineEdit_12->setText("0");
    ui->lineEdit_4->setText("20");
    ui->lineEdit_14->setText("0");
    ui->lineEdit_yuzhi->setText("70");
    ui->comboBox_2->setCurrentText("无旋转");
    ui->comboBox_3->setCurrentText("间歇触发模式");
    ui->lineEdit_5->setText("80");
    ui->lineEdit_9->setText("7");
    ui->lineEdit_10->setText("120");
    ui->lineEdit_11->setText("0.45");
    ui->lineEdit_15->setText("0.27");
}

void Widget::on_pushButton_clicked()
{

    // 获取 LineEdit 的当前文本（假设对象名为 lineEdit）
    QString lineEditValue = ui->lineEdit_21->text();

    int color=ui->comboBox_4->currentIndex();

    QMessageBox::information(this, "提示", "胶囊检测参数设置成功");
    // 发射信号，将值传递出去

    emit sendLineEditValue(lineEditValue,color);
}
