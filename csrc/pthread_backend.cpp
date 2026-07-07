#include "pthread_backend.h"
#include <fstream>

void write_file(const std::string &filename, const std::string &content)
{
    std::ofstream file(filename, std::ios::app);
    file << content << std::endl;
    file.close();
}

void PthreadAsyncIO::write(int fd, void *buffer, size_t n_bytes, unsigned long long offset, callback_t callback)
{
    auto fut = this->pool.submit_task(
        [this, fd, buffer, n_bytes, offset]
        {
            auto val = pwrite(fd, buffer, n_bytes, offset);
            if (this->is_debug)
            {
                auto cur_tasks = this->tasks_in_progress.fetch_add(1);
                if (cur_tasks + 1 == this->total_tasks)
                {
                    if (this->debug_log.empty())
                    {
                        std::cout << "All tasks are completed" << std::endl;
                    }
                    else
                    {
                        write_file(this->debug_log, "All tasks are completed");
                    }
                }
            }
            return val;
        });
    this->write_fut.push_back(std::make_tuple(std::move(fut), callback));
}

void PthreadAsyncIO::writev(int fd, const iovec *iov, unsigned int iovcnt, unsigned long long offset, callback_t callback)
{
    auto fut = this->pool.submit_task(
        [fd, iov, iovcnt, offset]
        {
            return pwritev(fd, iov, iovcnt, offset);
        });
    this->write_fut.push_back(std::make_tuple(std::move(fut), callback));
}

void PthreadAsyncIO::read(int fd, void *buffer, size_t n_bytes, unsigned long long offset, callback_t callback)
{
    auto fut = this->pool.submit_task(
        [fd, buffer, n_bytes, offset]
        {
            return pread(fd, buffer, n_bytes, offset);
        });
    this->read_fut.push_back(std::make_tuple(std::move(fut), callback));
}

void PthreadAsyncIO::readv(int fd, const iovec *iov, unsigned int iovcnt, unsigned long long offset, callback_t callback)
{
    auto fut = this->pool.submit_task(
        [fd, iov, iovcnt, offset]
        {
            return preadv(fd, iov, iovcnt, offset);
        });
    this->read_fut.push_back(std::make_tuple(std::move(fut), callback));
}

void PthreadAsyncIO::get_event(WaitType wt)
{
    if (wt == NOWAIT)
        return;
    this->sync_write_events();
    this->sync_read_events();
}

void PthreadAsyncIO::sync_write_events()
{
    while (this->write_fut.size() > 0)
    {
        auto front = std::move(this->write_fut.front());
        this->write_fut.pop_front();

        auto fut(std::move(std::get<0>(front)));
        fut.wait();

        auto callback = std::get<1>(front);
        if (callback != nullptr)
        {
            callback();
        }
    }
}

void PthreadAsyncIO::sync_read_events()
{
    while (this->read_fut.size() > 0)
    {
        auto front = std::move(this->read_fut.front());
        this->read_fut.pop_front();

        auto fut(std::move(std::get<0>(front)));
        fut.wait();

        auto callback = std::get<1>(front);
        if (callback != nullptr)
        {
            callback();
        }
    }
}

void PthreadAsyncIO::synchronize()
{
    this->get_event(WAIT);
}

void PthreadAsyncIO::register_file(int fd) {}

void PthreadAsyncIO::register_h2d(unsigned int num_tensors)
{
    this->total_h2d = num_tensors;
}

void PthreadAsyncIO::sync_h2d()
{
    std::unique_lock<std::mutex> lock(this->mtx);
    this->cv.wait(lock, [this]
                  { return this->h2d_in_progress == this->total_h2d; }); // block until all in-progress h2d are completed
}

void PthreadAsyncIO::write_tensor(int fd, torch::Tensor t, unsigned long long offset, callback_t callback, std::optional<torch::Tensor> pinned)
{
    // Capture the current stream for the tensor's device so the GPU->CPU copy
    // on the worker thread runs on the same stream the caller set (mirrors the
    // CUDA behavior). Only one accelerator backend is expected to be active for
    // a given tensor; the other stream optional stays empty.
#ifndef DISABLE_CUDA
    c10::optional<c10::cuda::CUDAStream> cuda_stream;
    if (is_cuda_tensor(t))
        cuda_stream = c10::cuda::getCurrentCUDAStream();
#endif
#ifndef DISABLE_MLU
    c10::optional<torch_mlu::MLUStream> mlu_stream;
    if (is_mlu_tensor(t))
        mlu_stream = torch_mlu::getCurrentMLUStream();
#endif
    if (!is_device_tensor(t))
    {
        auto cur_h2d = this->h2d_in_progress.fetch_add(1); // already moved to cpu
        if (cur_h2d + 1 == this->total_h2d)
        { // notify when all h2d are completed and safe to optimizer.step()
            std::lock_guard<std::mutex> lock(this->mtx);
            cv.notify_one();
        }
    }
    auto fut = this->pool.submit_task(
        [this, fd, t, offset, pinned
#ifndef DISABLE_CUDA
         , cuda_stream
#endif
#ifndef DISABLE_MLU
         , mlu_stream
#endif
        ]
        {
            torch::Tensor cpu_tensor;
            if (is_device_tensor(t))
            {
#ifndef DISABLE_CUDA
                if (is_cuda_tensor(t))
                {
                    at::cuda::CUDAStreamGuard guard(*cuda_stream); // https://pytorch.org/cppdocs/notes/tensor_cuda_stream.html
                    cpu_tensor = to_cpu_sync(t, pinned);
                }
                else
#endif
#ifndef DISABLE_MLU
                    if (is_mlu_tensor(t))
                    {
                        torch_mlu::mlu::MLUStreamGuard guard(*mlu_stream);
                        cpu_tensor = to_cpu_sync(t, pinned);
                    }
                    else
#endif
                    {
                        // Unknown device tensor; fall back to a plain CPU copy.
                        cpu_tensor = to_cpu_sync(t, pinned);
                    }
                auto cur_h2d = this->h2d_in_progress.fetch_add(1);
                if (cur_h2d + 1 == this->total_h2d)
                { // notify when all h2d are completed and safe to optimizer.step()
                    std::lock_guard<std::mutex> lock(this->mtx);
                    cv.notify_one();
                }
            }
            else
            {
                cpu_tensor = t;
            }
            void *buf = cpu_tensor.data_ptr();
            size_t n_bytes = cpu_tensor.numel() * cpu_tensor.element_size();
            auto val = pwrite(fd, buf, n_bytes, offset);
            if (this->is_debug)
            {
                auto cur_tasks = this->tasks_in_progress.fetch_add(1);
                if (cur_tasks + 1 == this->total_tasks)
                {
                    if (this->debug_log.empty())
                    {
                        std::cout << "All tasks are completed" << std::endl;
                    }
                    else
                    {
                        write_file(this->debug_log, "All tasks are completed");
                    }
                }
            }
            return val;
        });
    this->write_fut.push_back(std::make_tuple(std::move(fut), callback));
}

void PthreadAsyncIO::register_tasks(unsigned int num_tasks)
{
    if (this->is_debug)
    {
        this->tasks_in_progress.store(num_tasks);
    }
}