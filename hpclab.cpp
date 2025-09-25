#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>

using namespace std;

// Serial matrix multiplication
void serialMatMul(const vector<double> &A, const vector<double> &B, vector<double> &C,
                  int M, int K, int N) {
    for (int i=0; i<M; i++) {
        for (int j=0; j<N; j++) {
            double sum = 0;
            for (int k=0; k<K; k++) {
                sum += A[i*K + k] * B[k*N + j];
            }
            C[i*N + j] = sum;
        }
    }
}

// Cannon's algorithm block multiplication
void multiplyAddBlock(const vector<double> &Ablock, const vector<double> &Bblock,
                      vector<double> &Cblock, int blockM, int blockK, int blockN) {
    for (int i = 0; i < blockM; i++) {
        for (int j = 0; j < blockN; j++) {
            double sum = 0.0;
            for (int k = 0; k < blockK; k++) {
                sum += Ablock[i*blockK + k] * Bblock[k*blockN + j];
            }
            Cblock[i*blockN + j] += sum;
        }
    }
}

// Parallel Cannon multiplication
void parallelCannonMultiply(const vector<double> &A, const vector<double> &B, vector<double> &C,
                            int M, int K, int N, MPI_Comm grid_comm, int rank, int q) {

    int blockM = M / q;
    int blockK = K / q;
    int blockN = N / q;

    int coords[2];
    MPI_Cart_coords(grid_comm, rank, 2, coords);
    int myRow = coords[0], myCol = coords[1];

    vector<double> Ablock(blockM * blockK);
    vector<double> Bblock(blockK * blockN);
    vector<double> Cblock(blockM * blockN, 0.0);

    // Scatter A blocks
    if(rank == 0) {
        for(int r=0; r<q; r++) {
            for(int c=0; c<q; c++) {
                int dest_rank;
                int coords_tmp[2] = {r, c};
                MPI_Cart_rank(grid_comm, coords_tmp, &dest_rank);

                vector<double> tempA(blockM * blockK);
                for(int i=0; i<blockM; i++)
                    for(int j=0; j<blockK; j++)
                        tempA[i*blockK + j] = A[(r*blockM + i)*K + (c*blockK + j)];

                if(dest_rank == 0)
                    Ablock = tempA;
                else
                    MPI_Send(tempA.data(), blockM*blockK, MPI_DOUBLE, dest_rank, 10, MPI_COMM_WORLD);
            }
        }
    } else {
        MPI_Recv(Ablock.data(), blockM*blockK, MPI_DOUBLE, 0, 10, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // Scatter B blocks
    if(rank == 0) {
        for(int r=0; r<q; r++) {
            for(int c=0; c<q; c++) {
                int dest_rank;
                int coords_tmp[2] = {r, c};
                MPI_Cart_rank(grid_comm, coords_tmp, &dest_rank);

                vector<double> tempB(blockK * blockN);
                for(int i=0; i<blockK; i++)
                    for(int j=0; j<blockN; j++)
                        tempB[i*blockN + j] = B[(r*blockK + i)*N + (c*blockN + j)];

                if(dest_rank == 0)
                    Bblock = tempB;
                else
                    MPI_Send(tempB.data(), blockK*blockN, MPI_DOUBLE, dest_rank, 20, MPI_COMM_WORLD);
            }
        }
    } else {
        MPI_Recv(Bblock.data(), blockK*blockN, MPI_DOUBLE, 0, 20, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // Initial alignment
    for(int shift=0; shift<myRow; shift++) {
        int src,dst;
        MPI_Cart_shift(grid_comm,1,-1,&src,&dst);
        MPI_Sendrecv_replace(Ablock.data(), blockM*blockK, MPI_DOUBLE, dst, 30, src, 30, grid_comm, MPI_STATUS_IGNORE);
    }
    for(int shift=0; shift<myCol; shift++) {
        int src,dst;
        MPI_Cart_shift(grid_comm,0,-1,&src,&dst);
        MPI_Sendrecv_replace(Bblock.data(), blockK*blockN, MPI_DOUBLE, dst, 40, src, 40, grid_comm, MPI_STATUS_IGNORE);
    }

    // Start timing
    double start_time = MPI_Wtime();

    // Cannon's main loop
    for(int iter=0; iter<q; iter++) {
        multiplyAddBlock(Ablock,Bblock,Cblock,blockM,blockK,blockN);

        int srcA,dstA;
        MPI_Cart_shift(grid_comm,1,-1,&srcA,&dstA);
        MPI_Sendrecv_replace(Ablock.data(),blockM*blockK,MPI_DOUBLE,dstA,50,srcA,50,grid_comm,MPI_STATUS_IGNORE);

        int srcB,dstB;
        MPI_Cart_shift(grid_comm,0,-1,&srcB,&dstB);
        MPI_Sendrecv_replace(Bblock.data(),blockK*blockN,MPI_DOUBLE,dstB,60,srcB,60,grid_comm,MPI_STATUS_IGNORE);
    }

    double end_time = MPI_Wtime();
    double local_time = end_time - start_time;
    double max_time;
    MPI_Reduce(&local_time,&max_time,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

    if(rank==0)
        cout << "[Rank 0] Cannon multiplication took " << max_time << " seconds." << endl;

    // Gather C blocks
    if(rank==0) {
        for(int i=0;i<blockM;i++)
            for(int j=0;j<blockN;j++)
                C[i*N+j]=Cblock[i*blockN+j];

        for(int r=0;r<q;r++){
            for(int c=0;c<q;c++){
                int src_rank;
                int coords_tmp[2]={r,c};
                MPI_Cart_rank(grid_comm,coords_tmp,&src_rank);
                if(src_rank==0) continue;

                vector<double> tempC(blockM*blockN);
                MPI_Recv(tempC.data(),blockM*blockN,MPI_DOUBLE,src_rank,70,MPI_COMM_WORLD,MPI_STATUS_IGNORE);

                for(int i=0;i<blockM;i++)
                    for(int j=0;j<blockN;j++)
                        C[(r*blockM+i)*N+(c*blockN+j)] = tempC[i*blockN+j];
            }
        }
    } else {
        MPI_Send(Cblock.data(),blockM*blockN,MPI_DOUBLE,0,70,MPI_COMM_WORLD);
    }
}

// Test correctness
bool testCorrectness(int M,int K,int N,MPI_Comm grid_comm,int rank,int size){
    if(rank==0) cout << "[Rank 0] Running correctness test..." << endl;

    vector<double> A(M*K);
    vector<double> B(K*N,0.0);
    vector<double> C_serial(M*N,0.0);
    vector<double> C_parallel(M*N,0.0);

    srand(100);
    for(int i=0;i<M*K;i++)
        A[i] = (double)(rand())/RAND_MAX;

    for(int i=0;i<K;i++)
        B[i*N + i] = 1.0;

    if(rank==0)
        serialMatMul(A,B,C_serial,M,K,N);

    parallelCannonMultiply(A,B,C_parallel,M,K,N,grid_comm,rank,(int)sqrt(size));

    if(rank==0){
        for(int i=0;i<M*N;i++){
            if(fabs(C_serial[i]-C_parallel[i])>1e-9){
                cout << "Mismatch at index "<<i<<endl;
                return false;
            }
        }
        cout << "[Rank 0] Serial vs Parallel result: PASSED ✅" << endl;
    }
    return true;
}

// Main
int main(int argc,char** argv){
    MPI_Init(&argc,&argv);

    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    bool do_check=false;
    for(int i=1;i<argc;i++){
        if(strcmp(argv[i],"--check")==0)
            do_check=true;
    }

    int q = (int)sqrt(size);
    if(q*q != size){
        if(rank==0) cerr << "Number of processes must be a perfect square.\n";
        MPI_Abort(MPI_COMM_WORLD,-1);
    }

    const int M=6000,K=6000,N=6000; // smaller for test; increase for large runs

    if(M%q!=0 || K%q!=0 || N%q!=0){
        if(rank==0) cerr << "Matrix dimensions must be divisible by sqrt(P).\n";
        MPI_Abort(MPI_COMM_WORLD,-1);
    }

    int dims[2]={q,q};
    int periods[2]={1,1};
    MPI_Comm grid_comm;
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,1,&grid_comm);

    if(do_check){
        testCorrectness(M,K,N,grid_comm,rank,size);
        MPI_Comm_free(&grid_comm);
        MPI_Finalize();
        return 0;
    }

    // If you want to just measure time without correctness
    vector<double> A(M*K),B(K*N,0.0),C(M*N,0.0);
    srand(100);
    for(int i=0;i<M*K;i++) A[i] = (double)(rand())/RAND_MAX;
    for(int i=0;i<K;i++) B[i*N + i] = 1.0;

    parallelCannonMultiply(A,B,C,M,K,N,grid_comm,rank,q);

    MPI_Comm_free(&grid_comm);
    MPI_Finalize();
    return 0;
}

