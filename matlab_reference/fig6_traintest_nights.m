% fig6_traintest_nights.m - generalisation check: train on Night 1,
% test on the entirely unseen Night 2

load('calls_with_band.mat');

durs = [calls.duration_ms]';
rmss = [calls.rms]';
zcrs = [calls.zcr]';
bws = [calls.bandwidth_khz]';
features = normalize([durs, rmss, zcrs, bws], 'range');
labels = band;

is_night1 = strcmp({calls.date}, '20251214')';
is_night2 = strcmp({calls.date}, '20251215')';

featuresTrain = features(is_night1,:);
labelsTrain = labels(is_night1);
featuresTest = features(is_night2,:);
labelsTest = labels(is_night2);

fprintf('Night 1 (14 Dec) calls: %d | Night 2 (15 Dec) calls: %d\n', ...
    sum(is_night1), sum(is_night2));

mdl = fitcknn(featuresTrain, labelsTrain, 'NumNeighbors', 5);
modelPredictions = predict(mdl, featuresTest);
actualLabels = labelsTest;

C = confusionmat(actualLabels, modelPredictions);
disp('Confusion matrix, Night-1-trained model tested on Night-2:');
disp(C);

accuracy = sum(diag(C)) / sum(C(:));
fprintf('Night-2 (unseen) test accuracy: %.1f%%\n', 100*accuracy);

fig = figure;
confusionchart(C, unique(labels));
title('K-NN trained on Night 1, tested on unseen Night 2');
print(fig, 'fig6_confusion_nights.pdf', '-dpdf', '-bestfit');
disp('saved fig6_confusion_nights.pdf')