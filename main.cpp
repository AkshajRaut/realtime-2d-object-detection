/*
Akshaj Raut
Atharva Nayak

CS 5330 Computer Vision
Spring 2025

Project 3  - 2D Object Recognition
*/

#include <QApplication>
#include <QMainWindow>
#include <QTimer>
#include <QLabel>
#include <QPushButton>
#include <QLineEdit>
#include <QHBoxLayout>
#include <QVBoxLayout>
#include <QGroupBox>
#include <QTextEdit>
#include <QInputDialog>
#include <QMessageBox>
#include <QTableWidget>
#include <QHeaderView>
#include <QComboBox>
#include <QImage>
#include <QPixmap>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <limits>
#include <set>
#include <map>
#include <iomanip>

using namespace cv;
using namespace std;

//----------------------------------------------------------
// Structures
//----------------------------------------------------------
struct RegionFeatures {
    int label; // region id (from connected components)
    double area;
    double percentFilled;
    double aspectRatio;
    RotatedRect orientedBB;
    Point2f centroid;
    Vec2d axisOfLeastMoment; // Unit vector along the axis of least moment
};

struct TrainingSample {
    string label;
    vector<double> features; // [area, aspectRatio, percentFilled, axisX, axisY]
};

//----------------------------------------------------------
// Custom Thresholding from Scratch
//----------------------------------------------------------
Mat thresholdFrame(const Mat& frame) {
    if (frame.empty() || frame.channels() != 3)
        return Mat();
    // Convert to grayscale manually
    Mat gray(frame.rows, frame.cols, CV_8UC1);
    for (int row = 0; row < frame.rows; row++) {
        for (int col = 0; col < frame.cols; col++) {
            Vec3b intensity = frame.at<Vec3b>(row, col);
            uchar grayValue = static_cast<uchar>(
                0.114 * intensity[0] + 0.587 * intensity[1] + 0.299 * intensity[2]
            );
            gray.at<uchar>(row, col) = grayValue;
        }
    }
    // Apply 5x5 Gaussian blur manually (separable kernel: [1, 2, 4, 2, 1])
    Mat temp = gray.clone();
    Mat blurred = gray.clone();
    int kernel[5] = {1, 2, 4, 2, 1};
    int kernelSum = 16;
    for (int y = 0; y < gray.rows; y++) {
        for (int x = 2; x < gray.cols - 2; x++) {
            int sum = 0;
            for (int k = -2; k <= 2; k++) {
                sum += gray.at<uchar>(y, x + k) * kernel[k + 2];
            }
            temp.at<uchar>(y, x) = sum / kernelSum;
        }
    }
    for (int y = 2; y < gray.rows - 2; y++) {
        for (int x = 0; x < gray.cols; x++) {
            int sum = 0;
            for (int k = -2; k <= 2; k++) {
                sum += temp.at<uchar>(y + k, x) * kernel[k + 2];
            }
            blurred.at<uchar>(y, x) = sum / kernelSum;
        }
    }
    // Otsu's threshold
    int histogram[256] = {0};
    for (int i = 0; i < blurred.rows; i++) {
        for (int j = 0; j < blurred.cols; j++) {
            uchar val = blurred.at<uchar>(i, j);
            histogram[val]++;
        }
    }
    int totalPixels = blurred.rows * blurred.cols;
    double sumHist = 0;
    for (int t = 0; t < 256; t++) {
        sumHist += t * histogram[t];
    }
    double sumB = 0;
    int wB = 0, wF = 0;
    double maxVariance = 0;
    int otsuThreshold = 0;
    for (int t = 0; t < 256; t++) {
        wB += histogram[t];
        if (wB == 0)
            continue;
        wF = totalPixels - wB;
        if (wF == 0)
            break;
        sumB += t * histogram[t];
        double mB = sumB / static_cast<double>(wB);
        double mF = (sumHist - sumB) / static_cast<double>(wF);
        double betweenVariance = static_cast<double>(wB) * wF * (mB - mF) * (mB - mF);
        if (betweenVariance > maxVariance) {
            maxVariance = betweenVariance;
            otsuThreshold = t;
        }
    }
    Mat thresh(blurred.rows, blurred.cols, CV_8UC1);
    for (int i = 0; i < blurred.rows; i++) {
        for (int j = 0; j < blurred.cols; j++) {
            uchar pixel = blurred.at<uchar>(i, j);
            thresh.at<uchar>(i, j) = (pixel > otsuThreshold) ? 0 : 255;
        }
    }
    return thresh;
}

//----------------------------------------------------------
// Custom Binary Cleaning (Dilation/Erosion from Scratch)
//----------------------------------------------------------
Mat dilateImage(const Mat &src, const Mat &kernel) {
    Mat dst = Mat::zeros(src.size(), src.type());
    int kRows = kernel.rows, kCols = kernel.cols;
    int anchorY = kRows / 2, anchorX = kCols / 2;
    for (int i = 0; i < src.rows; i++) {
        for (int j = 0; j < src.cols; j++) {
            bool foundForeground = false;
            for (int m = -anchorY; m <= anchorY && !foundForeground; m++) {
                for (int n = -anchorX; n <= anchorX; n++) {
                    int y = i + m, x = j + n;
                    if (y >= 0 && y < src.rows && x >= 0 && x < src.cols) {
                        if (kernel.at<uchar>(m + anchorY, n + anchorX) != 0 &&
                            src.at<uchar>(y, x) == 255) {
                            foundForeground = true;
                            break;
                        }
                    }
                }
            }
            dst.at<uchar>(i, j) = foundForeground ? 255 : 0;
        }
    }
    return dst;
}

Mat erodeImage(const Mat &src, const Mat &kernel) {
    Mat dst = Mat::zeros(src.size(), src.type());
    int kRows = kernel.rows, kCols = kernel.cols;
    int anchorY = kRows / 2, anchorX = kCols / 2;
    for (int i = 0; i < src.rows; i++) {
        for (int j = 0; j < src.cols; j++) {
            bool fits = true;
            for (int m = -anchorY; m <= anchorY && fits; m++) {
                for (int n = -anchorX; n <= anchorX; n++) {
                    int y = i + m, x = j + n;
                    if (y < 0 || y >= src.rows || x < 0 || x >= src.cols ||
                        (kernel.at<uchar>(m + anchorY, n + anchorX) != 0 &&
                         src.at<uchar>(y, x) != 255)) {
                        fits = false;
                        break;
                    }
                }
            }
            dst.at<uchar>(i, j) = fits ? 255 : 0;
        }
    }
    return dst;
}

Mat cleanBinaryImage(const Mat& binaryImage) {
    Mat kernel = Mat::ones(3, 3, CV_8U);
    Mat dilated = dilateImage(binaryImage, kernel);
    Mat closed = erodeImage(dilated, kernel);
    Mat eroded = erodeImage(closed, kernel);
    Mat cleaned = dilateImage(eroded, kernel);
    return cleaned;
}

//----------------------------------------------------------
// Connected Components / Segmentation
//----------------------------------------------------------
Mat segmentRegions(const Mat& cleanedImage, int minRegionSize, Mat& labelsOut, Mat& stats, Mat& centroids) {
    int numComponents = connectedComponentsWithStats(cleanedImage, labelsOut, stats, centroids, 8, CV_32S);
    Mat regionMap(cleanedImage.size(), CV_8UC3, Scalar(0, 0, 0));
    vector<Vec3b> colors(numComponents);
    colors[0] = Vec3b(0, 0, 0);
    RNG rng(12345);
    for (int i = 1; i < numComponents; i++) {
        int area = stats.at<int>(i, CC_STAT_AREA);
        if (area >= minRegionSize)
            colors[i] = Vec3b(rng.uniform(0,256), rng.uniform(0,256), rng.uniform(0,256));
        else
            colors[i] = Vec3b(0,0,0);
    }
    for (int y = 0; y < labelsOut.rows; y++) {
        for (int x = 0; x < labelsOut.cols; x++){
            int label = labelsOut.at<int>(y, x);
            regionMap.at<Vec3b>(y, x) = colors[label];
        }
    }
    return regionMap;
}

//----------------------------------------------------------
// Feature Extraction, Training Sample Management, etc.
//----------------------------------------------------------
void computeRegionFeatures(const Mat& labels, int regionID, RegionFeatures& features) {
    Mat mask = (labels == regionID);
    mask.convertTo(mask, CV_8U);
    Moments m = moments(mask, true);
    features.area = m.m00;
    if (m.m00 != 0)
        features.centroid = Point2f(float(m.m10/m.m00), float(m.m01/m.m00));
    else
        features.centroid = Point2f(0, 0);
    double a = m.mu20 / (m.m00 + 1e-10);
    double b = m.mu11 / (m.m00 + 1e-10);
    double c = m.mu02 / (m.m00 + 1e-10);
    Mat cov = (Mat_<double>(2,2) << a, b, b, c);
    Mat eigenvalues, eigenvectors;
    eigen(cov, eigenvalues, eigenvectors);
    features.axisOfLeastMoment = Vec2d(eigenvectors.at<double>(1,0), eigenvectors.at<double>(1,1));
    vector<vector<Point>> contours;
    findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if (!contours.empty()){
        features.orientedBB = minAreaRect(contours[0]);
        double bbArea = features.orientedBB.size.width * features.orientedBB.size.height;
        features.percentFilled = (bbArea > 0) ? features.area / bbArea : 0;
        double w = features.orientedBB.size.width, h = features.orientedBB.size.height;
        features.aspectRatio = (w < h) ? (w/h) : (h/w);
    } else {
        features.orientedBB = RotatedRect(Point2f(0,0), Size2f(0,0), 0);
        features.percentFilled = 0;
        features.aspectRatio = 0;
    }
    features.label = regionID;
}

void appendTrainingSample(const string& filename, const string& objectLabel, const RegionFeatures& features) {
    ofstream ofs(filename, ios::app);
    if (!ofs.is_open()){
        cerr << "Error: Unable to open training data file." << endl;
        return;
    }
    ofs << objectLabel << ","
        << features.area << ","
        << features.aspectRatio << ","
        << features.percentFilled << ","
        << features.axisOfLeastMoment[0] << ","
        << features.axisOfLeastMoment[1] << "\n";
    ofs.close();
    cout << "Training sample saved for label: " << objectLabel << endl;
}

vector<TrainingSample> loadTrainingData(const string& filename) {
    vector<TrainingSample> samples;
    ifstream ifs(filename);
    if (!ifs.is_open()){
        cerr << "Warning: Training data file not found: " << filename << endl;
        return samples;
    }
    string line;
    while(getline(ifs, line)){
        if(line.empty()) continue;
        stringstream ss(line);
        string token;
        TrainingSample sample;
        if (!getline(ss, token, ',')) continue;
        sample.label = token;
        while(getline(ss, token, ',')){
            try { sample.features.push_back(stod(token)); }
            catch(exception& e){ sample.features.push_back(0.0); }
        }
        if (sample.features.size() == 5)
            samples.push_back(sample);
    }
    ifs.close();
    cout << "Loaded " << samples.size() << " training samples." << endl;
    return samples;
}

vector<double> computeStdevs(const vector<TrainingSample>& samples) {
    size_t numSamples = samples.size(), numFeatures = 5;
    vector<double> means(numFeatures, 0.0), stdevs(numFeatures, 0.0);
    for (const auto& s : samples)
        for (size_t i = 0; i < numFeatures; i++)
            means[i] += s.features[i];
    for (size_t i = 0; i < numFeatures; i++)
        means[i] /= numSamples;
    for (const auto& s : samples)
        for (size_t i = 0; i < numFeatures; i++)
            stdevs[i] += (s.features[i] - means[i]) * (s.features[i] - means[i]);
    for (size_t i = 0; i < numFeatures; i++){
        stdevs[i] = sqrt(stdevs[i] / (numSamples - 1));
        if (stdevs[i] < 1e-6)
            stdevs[i] = 1.0;
    }
    return stdevs;
}

//----------------------------------------------------------
// Baseline Classifier: Scaled Euclidean distance
//----------------------------------------------------------
string classifySampleEuclidean(const vector<double>& newFeatures,
                      const vector<TrainingSample>& trainingSamples,
                      const vector<double>& stdevs) {
    string bestLabel = "Unknown";
    double bestDistance = numeric_limits<double>::max();
    for (const auto& sample : trainingSamples) {
        double distSquared = 0.0;
        for (size_t i = 0; i < newFeatures.size(); i++){
            double diff = (newFeatures[i] - sample.features[i]) / stdevs[i];
            distSquared += diff * diff;
        }
        double distance = sqrt(distSquared);
        if (distance < bestDistance){
            bestDistance = distance;
            bestLabel = sample.label;
        }
    }
    return bestLabel;
}

//----------------------------------------------------------
// Second Classifier: Cosine distance
//----------------------------------------------------------
string classifySampleCosine(const vector<double>& newFeatures,
                            const vector<TrainingSample>& trainingSamples) {
    string bestLabel = "Unknown";
    double bestCosineDistance = numeric_limits<double>::max();
    for (const auto& sample : trainingSamples) {
        double dot = 0.0, normA = 0.0, normB = 0.0;
        for (size_t i = 0; i < newFeatures.size(); i++){
            dot += newFeatures[i] * sample.features[i];
            normA += newFeatures[i] * newFeatures[i];
            normB += sample.features[i] * sample.features[i];
        }
        normA = sqrt(normA);
        normB = sqrt(normB);
        double cosineSimilarity = (normA > 0 && normB > 0) ? (dot / (normA * normB)) : 0.0;
        double cosineDistance = 1.0 - cosineSimilarity;
        if (cosineDistance < bestCosineDistance) {
            bestCosineDistance = cosineDistance;
            bestLabel = sample.label;
        }
    }
    return bestLabel;
}

//----------------------------------------------------------
// Mapping and Confusion Matrix (for evaluation)
//----------------------------------------------------------
void computeLabelMapping(const vector<TrainingSample>& samples,
                         vector<string>& uniqueLabels,
                         map<string, int>& labelToIndex) {
    set<string> labelSet;
    for (const auto& sample : samples)
        labelSet.insert(sample.label);
    uniqueLabels.assign(labelSet.begin(), labelSet.end());
    for (size_t i = 0; i < uniqueLabels.size(); i++)
        labelToIndex[uniqueLabels[i]] = static_cast<int>(i);
}

void printConfusionMatrix(const vector<vector<int>>& confusionMatrix,
                          const vector<string>& uniqueLabels) {
    const int COL_WIDTH = 12;
    cout << "\nConfusion Matrix (True labels as rows, Predicted labels as columns):\n";
    cout << left << setw(COL_WIDTH) << "";
    for (const auto& lab : uniqueLabels)
        cout << left << setw(COL_WIDTH) << lab;
    cout << "\n";
    for (size_t i = 0; i < confusionMatrix.size(); i++){
        cout << left << setw(COL_WIDTH) << uniqueLabels[i];
        for (size_t j = 0; j < confusionMatrix[i].size(); j++){
            cout << left << setw(COL_WIDTH) << confusionMatrix[i][j];
        }
        cout << "\n";
    }
}

// New helper: Save all training samples to CSV (overwrite file)
void saveTrainingData(const string& filename, const vector<TrainingSample>& samples) {
    ofstream ofs(filename);
    for (const auto& s : samples) {
        ofs << s.label;
        for (const auto& feat : s.features)
            ofs << "," << feat;
        ofs << "\n";
    }
    ofs.close();
}

//----------------------------------------------------------
// Helper: Convert cv::Mat to QImage
//----------------------------------------------------------
QImage matToQImage(const Mat &mat) {
    if (mat.type() == CV_8UC3) {
        Mat rgb;
        cvtColor(mat, rgb, COLOR_BGR2RGB);
        return QImage((const unsigned char*)(rgb.data),
                      rgb.cols, rgb.rows, rgb.step,
                      QImage::Format_RGB888).copy();
    } else if (mat.type() == CV_8UC1) {
        return QImage((const unsigned char*)(mat.data),
                      mat.cols, mat.rows, mat.step,
                      QImage::Format_Grayscale8).copy();
    }
    return QImage();
}

//----------------------------------------------------------
// MainWindow: Qt GUI with DB management, classifier selection, and resizable camera view
//----------------------------------------------------------
#include <QWidget>
class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    MainWindow(QWidget* parent = nullptr)
      : QMainWindow(parent),
        minRegionSize(500),
        trainingFilename("../training_data.csv")
    {
        // Initialize OpenCV capture
        if (!cap.open(0)) {
            QMessageBox::critical(this, "Error", "Could not open video stream.");
            exit(-1);
        }
        // Load training data
        trainingSamples = loadTrainingData(trainingFilename);
        if (!trainingSamples.empty())
            stdevs = computeStdevs(trainingSamples);
        if (!trainingSamples.empty()){
            computeLabelMapping(trainingSamples, uniqueLabels, labelToIndex);
            confusionMatrix.assign(uniqueLabels.size(), vector<int>(uniqueLabels.size(), 0));
        }
        
        // Set up GUI widgets
        videoLabel = new QLabel;
        videoLabel->setMinimumSize(640, 480);
        
        labelEdit = new QLineEdit;
        labelEdit->setPlaceholderText("Enter label for new sample");
        
        addSampleButton = new QPushButton("Add Training Sample");
        evaluateSampleButton = new QPushButton("Evaluate Sample");
        reloadDataButton = new QPushButton("Reload Training Data");
        
        // New: Classifier selection combo box
        classifierComboBox = new QComboBox;
        classifierComboBox->addItem("Euclidean");
        classifierComboBox->addItem("Cosine");
        
        // --- Database management panel ---
        dbTable = new QTableWidget;
        dbTable->setColumnCount(6);
        dbTable->setHorizontalHeaderLabels(QStringList() << "Label" << "Area" << "Aspect Ratio" 
                                                         << "Percent Filled" << "Axis X" << "Axis Y");
        dbTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
        deleteButton = new QPushButton("Delete Selected");
        editButton = new QPushButton("Edit Selected");
        
        QHBoxLayout* dbButtonsLayout = new QHBoxLayout;
        dbButtonsLayout->addWidget(editButton);
        dbButtonsLayout->addWidget(deleteButton);
        
        QVBoxLayout* dbLayout = new QVBoxLayout;
        dbLayout->addWidget(dbTable);
        dbLayout->addLayout(dbButtonsLayout);
        
        QGroupBox* dbGroupBox = new QGroupBox("Database Management");
        dbGroupBox->setLayout(dbLayout);
        updateDBTable();
        
        logTextEdit = new QTextEdit;
        logTextEdit->setReadOnly(true);
        
        // Layout for top controls
        QHBoxLayout* controlLayout = new QHBoxLayout;
        controlLayout->addWidget(labelEdit);
        controlLayout->addWidget(addSampleButton);
        controlLayout->addWidget(evaluateSampleButton);
        controlLayout->addWidget(reloadDataButton);
        controlLayout->addWidget(classifierComboBox);
        
        // Main layout
        QVBoxLayout* mainLayout = new QVBoxLayout;
        mainLayout->addWidget(videoLabel);
        mainLayout->addLayout(controlLayout);
        mainLayout->addWidget(dbGroupBox);
        mainLayout->addWidget(logTextEdit);
        
        QWidget* centralWidget = new QWidget;
        centralWidget->setLayout(mainLayout);
        setCentralWidget(centralWidget);
        setWindowTitle("2D Obeject Recognition");
        
        // Timer to update video frame
        timer = new QTimer(this);
        connect(timer, &QTimer::timeout, this, &MainWindow::updateFrame);
        timer->start(30);
        
        // Button connections
        connect(addSampleButton, &QPushButton::clicked, this, &MainWindow::addTrainingSample);
        connect(evaluateSampleButton, &QPushButton::clicked, this, &MainWindow::evaluateSample);
        connect(reloadDataButton, &QPushButton::clicked, this, &MainWindow::reloadTrainingData);
        
        // DB management button connections
        connect(deleteButton, &QPushButton::clicked, this, &MainWindow::deleteSelectedSample);
        connect(editButton, &QPushButton::clicked, this, &MainWindow::editSelectedSample);
    }
    
    ~MainWindow(){
        cap.release();
    }
    
public slots:
    // updateFrame(): Process camera frame and display it resized to fit videoLabel.
    void updateFrame() {
        Mat frame;
        if (!cap.read(frame))
            return;
        
        Mat threshFrame = thresholdFrame(frame);
        Mat cleanedFrame = cleanBinaryImage(threshFrame);
        Mat labels, stats, centroids;
        Mat regionMap = segmentRegions(cleanedFrame, minRegionSize, labels, stats, centroids);
        
        int bestLabelRegion = -1;
        double bestArea = 0;
        int numComponents = stats.rows;
        for (int i = 1; i < numComponents; i++) {
            int area = stats.at<int>(i, CC_STAT_AREA);
            if (area >= minRegionSize && area > bestArea) {
                bestArea = area;
                bestLabelRegion = i;
            }
        }
        
        Mat output = frame.clone();
        currentPredictedLabel = "None";
        if (bestLabelRegion != -1) {
            computeRegionFeatures(labels, bestLabelRegion, currentRegion);
            Point2f rect_points[4];
            currentRegion.orientedBB.points(rect_points);
            for (int j = 0; j < 4; j++) {
                line(output, rect_points[j], rect_points[(j+1)%4], Scalar(0,255,0), 2);
            }
            Point2f axisEnd = currentRegion.centroid + 50 * Point2f(float(currentRegion.axisOfLeastMoment[0]),
                                                                    float(currentRegion.axisOfLeastMoment[1]));
            line(output, currentRegion.centroid, axisEnd, Scalar(255,0,0), 2);
            char text[100];
            snprintf(text, sizeof(text), "ID:%d AR:%.2f Fill:%.2f", currentRegion.label,
                     currentRegion.aspectRatio, currentRegion.percentFilled);
            putText(output, text, currentRegion.centroid, FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,255), 1);
            vector<double> newFeatures = {
                currentRegion.area,
                currentRegion.aspectRatio,
                currentRegion.percentFilled,
                currentRegion.axisOfLeastMoment[0],
                currentRegion.axisOfLeastMoment[1]
            };
            // Choose classifier based on combo box selection.
            string classifierType = classifierComboBox->currentText().toStdString();
            if (classifierType == "Euclidean") {
                currentPredictedLabel = classifySampleEuclidean(newFeatures, trainingSamples, stdevs);
            } else { // Cosine
                currentPredictedLabel = classifySampleCosine(newFeatures, trainingSamples);
            }
            putText(output, "Class: " + currentPredictedLabel,
                    currentRegion.centroid + Point2f(0, -20), FONT_HERSHEY_SIMPLEX, 0.7,
                    Scalar(0,255,255), 2);
        }
        QImage qimg = matToQImage(output);
        QPixmap pix = QPixmap::fromImage(qimg)
                        .scaled(videoLabel->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation);
        videoLabel->setPixmap(pix);
    }
    
    void addTrainingSample() {
        if (currentRegion.area <= 0) {
            logTextEdit->append("No valid region for training.");
            return;
        }
        QString labelStr = labelEdit->text();
        if (labelStr.isEmpty())
            labelStr = QInputDialog::getText(this, "Input", "Enter label for current object:");
        if (labelStr.isEmpty()){
            logTextEdit->append("No label entered; sample not saved.");
            return;
        }
        appendTrainingSample(trainingFilename, labelStr.toStdString(), currentRegion);
        logTextEdit->append("Training sample saved for label: " + labelStr);
        trainingSamples = loadTrainingData(trainingFilename);
        if (!trainingSamples.empty()){
            stdevs = computeStdevs(trainingSamples);
            computeLabelMapping(trainingSamples, uniqueLabels, labelToIndex);
            confusionMatrix.assign(uniqueLabels.size(), vector<int>(uniqueLabels.size(), 0));
            updateDBTable();
        }
    }
    
    void evaluateSample() {
        if (currentRegion.area <= 0 || trainingSamples.empty()){
            logTextEdit->append("No valid region for evaluation or no training data.");
            return;
        }
        QString trueLabel = QInputDialog::getText(this, "Evaluation", "Enter true label (valid labels: " +
                                                   QString::fromStdString(getUniqueLabelsString()) + "):");
        if (trueLabel.isEmpty()){
            logTextEdit->append("No label entered; evaluation sample not recorded.");
            return;
        }
        if (labelToIndex.find(trueLabel.toStdString()) != labelToIndex.end() &&
            labelToIndex.find(currentPredictedLabel) != labelToIndex.end()){
            int trueIdx = labelToIndex[trueLabel.toStdString()];
            int predIdx = labelToIndex[currentPredictedLabel];
            confusionMatrix[trueIdx][predIdx]++;
            logTextEdit->append("Evaluation recorded: True: " + trueLabel + ", Predicted: " +
                                QString::fromStdString(currentPredictedLabel));
        } else {
            logTextEdit->append("Label not recognized; evaluation not recorded.");
        }
    }
    
    void reloadTrainingData() {
        trainingSamples = loadTrainingData(trainingFilename);
        if (!trainingSamples.empty()){
            stdevs = computeStdevs(trainingSamples);
            computeLabelMapping(trainingSamples, uniqueLabels, labelToIndex);
            confusionMatrix.assign(uniqueLabels.size(), vector<int>(uniqueLabels.size(), 0));
            updateDBTable();
            logTextEdit->append("Training data reloaded.");
        }
    }
    
    // --- DB management slots ---
    void deleteSelectedSample() {
        int row = dbTable->currentRow();
        if (row < 0) return;
        if (QMessageBox::question(this, "Delete", "Delete selected sample?") == QMessageBox::Yes) {
            trainingSamples.erase(trainingSamples.begin() + row);
            saveTrainingData(trainingFilename, trainingSamples);
            updateDBTable();
            logTextEdit->append("Deleted sample at row " + QString::number(row));
        }
    }
    
    void editSelectedSample() {
        int row = dbTable->currentRow();
        if (row < 0) return;
        QString newLabel = QInputDialog::getText(this, "Edit Label", "Enter new label:",
                                                  QLineEdit::Normal, dbTable->item(row,0)->text());
        if (!newLabel.isEmpty()){
            trainingSamples[row].label = newLabel.toStdString();
            saveTrainingData(trainingFilename, trainingSamples);
            updateDBTable();
            logTextEdit->append("Edited sample at row " + QString::number(row));
        }
    }
    
private:
    string getUniqueLabelsString(){
        string s;
        for (const auto& lab : uniqueLabels)
            s += lab + " ";
        return s;
    }
    
    void updateDBTable() {
        dbTable->clearContents();
        dbTable->setRowCount(trainingSamples.size());
        for (int i = 0; i < trainingSamples.size(); i++){
            const TrainingSample &s = trainingSamples[i];
            dbTable->setItem(i, 0, new QTableWidgetItem(QString::fromStdString(s.label)));
            if (s.features.size() == 5) {
                dbTable->setItem(i, 1, new QTableWidgetItem(QString::number(s.features[0])));
                dbTable->setItem(i, 2, new QTableWidgetItem(QString::number(s.features[1])));
                dbTable->setItem(i, 3, new QTableWidgetItem(QString::number(s.features[2])));
                dbTable->setItem(i, 4, new QTableWidgetItem(QString::number(s.features[3])));
                dbTable->setItem(i, 5, new QTableWidgetItem(QString::number(s.features[4])));
            }
        }
    }
    
    VideoCapture cap;
    QTimer* timer;
    QLabel* videoLabel;
    QLineEdit* labelEdit;
    QPushButton *addSampleButton, *evaluateSampleButton, *reloadDataButton;
    QTextEdit* logTextEdit;
    QTableWidget* dbTable;
    QPushButton* deleteButton;
    QPushButton* editButton;
    QComboBox* classifierComboBox;
    
    int minRegionSize;
    string trainingFilename;
    vector<TrainingSample> trainingSamples;
    vector<double> stdevs;
    vector<string> uniqueLabels;
    map<string, int> labelToIndex;
    vector<vector<int>> confusionMatrix;
    
    RegionFeatures currentRegion;
    string currentPredictedLabel;
};

#include "main.moc"

int main(int argc, char *argv[])
{
    QApplication a(argc, argv);
    MainWindow w;
    w.show();
    return a.exec();
}