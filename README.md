选用了RGB中的experiment_1数据集
  对数据进行了清洗
  方法：Linear-Baseline线性回归、Physics-Ridge岭回归、Random Forest随机森林、GBDT精确连续分裂Boosting、LightGBM直方图分箱Boosting和Lightweight 2D-CNN基于亮度归一化、GroupNorm与3×3空间拓扑池化的轻量卷积网络
完成了三组实验：
  量程内整段留出交叉验证：将96帧时序切分为16个连续载荷段，对其中84帧使朋了7折交叉验证。其中Lightweight 2D-CNN精度最高。
  超量程高载荷外推验证：仅用前75%载荷步（Step1－526）训练，直接预测后25%从未见过的高载荷步。其中唯有唯有Physics-Ridge成功突破526天花板外推至571.9。
  屏幕背光衰减鲁棒性测试：所有模型仅在100%亮度训练，直接在70%和40%亮度图像上测试（模拟手机实拍或屏幕背光时的波动）：2D-CNN、GBDT、Random Forest和Physics-Ridge均有稳健表现。
