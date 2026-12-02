% fig5_classify.m - k-NN classification of call frequency-band groups

rng(42);

load('calls_with_band.mat');

durs = [calls.duration_ms]';
rmss = [calls.rms]';
zcrs = [calls.zcr]';
bws = [calls.bandwidth_khz]';

features = [durs, rmss, zcrs, bws];
features = normalize(features, 'range');

labels = band;

n = length(labels);
cv = cvpartition(n, 'HoldOut', 0.2);
idxTrain = training(cv);
idxTest = test(cv);

featuresTrain = features(idxTrain,:);
labelsTrain = labels(idxTrain);
featuresTest = features(idxTest,:);
labelsTest = labels(idxTest);

mdl = fitcknn(featuresTrain, labelsTrain, 'NumNeighbors', 5);
modelPredictions = predict(mdl, featuresTest);

actualLabels = labelsTest;

C = confusionmat(actualLabels, modelPredictions);
disp('Confusion matrix (rows=actual, cols=predicted):');
disp(C);

accuracy = sum(diag(C)) / sum(C(:));
fprintf('Test accuracy: %.1f%% (n_test=%d)\n', 100*accuracy, sum(idxTest));

fig = figure;
confusionchart(C, unique(labels));
title('K-NN classification of frequency-band call groups (20% held-out test set)');
print(fig, 'fig5_confusion.pdf', '-dpdf', '-bestfit');
disp('saved fig5_confusion.pdf')