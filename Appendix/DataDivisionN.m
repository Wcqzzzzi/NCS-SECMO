function [Train_A, Test_A] = DataDivisionN(A1)
    num =  size(A1.D, 1);
    train_num = ceil(0.8 * num);
    index = randperm(num, train_num);
    indexArray = zeros(1,num);
    indexArray(1,index) = true;
   
    Train_A.D = A1.D(logical(indexArray),:);
    Train_A.F = A1.F(logical(indexArray),:);
    Train_A.cV = A1.cV(logical(indexArray),:);
    Test_A.D = A1.D(logical(~indexArray),:);
    Test_A.F = A1.F(logical(~indexArray),:);
    Test_A.cV = A1.cV(logical(~indexArray),:);
    
end