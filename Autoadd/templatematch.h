#ifndef TEMPLATEMATCH_H
#define TEMPLATEMATCH_H
#include <opencv2/opencv.hpp>
#include<opencv2/highgui.hpp>
#include <iostream>
#include <vector>
#include <fstream>
#include <time.h>
#include <QtCore>
#include <QObject>
#include <mythread.h>
#include <CameraThread.h>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
using namespace cv;

class TemplateMatch:public QThread
{
    Q_OBJECT
public:
    explicit TemplateMatch(QObject* parent = nullptr) ;
    cv::Mat img;
    Mat *img1=nullptr;
    Mat *imgmuban=nullptr;
    Mat *imgshibie=nullptr;
    MyThread *myThread = NULL;
    CameraThread *cameraThread=NULL;
    cv::Mat templ,result;
    char window_title_1;
    char window_title_2;
    char window_title_3;
    int match_method;
    int kernelsize;
    int value;
    int width_min,width_max,height_min,height_max,block_size1,block_size2,fixedcols,fixedrows;
    int verticalKernelsize,horizontalKernelsize;
    Mat imageWithBoxes;
    vector<Point> rectTopCenterPoints;
    String input="";
//    int max_Trackbar = 5;
    double getMSSIM(cv::Mat& img1, cv::Mat& img2);
    double getSimilarity(const cv::Mat &img1, const cv::Mat &img2);
    int calculateOverlapArea(const cv::Rect& rect1, const cv::Rect& rect2);
    double calculateIOU(const cv::Rect& rectA, const cv::Rect& rectB);

signals:



public slots:
    void recemuban(Mat *img1);
    void receshibie(Mat*img2);
    double run1(vector<Mat> digitTemplates);
    double run2(vector<Mat> digitTemplates,vector<Mat> digitRigions);
    int run3(std::vector<cv::Mat> digitTemplates);
    double run4(cv::Mat singleTemplate);
    double run4_twostage(cv::Mat singleTemplate, double coarseScale);
    void jianceshibiestr(String string1);
    void extractDigits(const Mat &image, vector<Mat> &digitRegions);
    void caijiansize(int a,int b,int c,int d,int e, int g,int h,int i, int j);
    void kernel(int a);
    void ssimvalue(int s);
};

#endif // TEMPLATEMATCH_H
