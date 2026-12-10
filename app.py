"""Gradio entry point for the ZeroGPU face-restoration service."""

import gradio as gr

from restoration import (
    analyze_video,
    cancel_job,
    clean_expired_jobs,
    create_job,
    get_job_result,
    get_job_status,
    process_job,
    record_job_error,
    recover_interrupted_jobs,
    resume_job,
)

clean_expired_jobs()
recover_interrupted_jobs()

with gr.Blocks(title="Natural Face Restoration") as demo:
    gr.Markdown(
        "# Natural Face Restoration\n"
        "Upload a video for conservative, identity-preserving CodeFormer restoration. "
        "GPU work is queued separately from CPU-only media inspection."
    )
    with gr.Tab("Restore video"):
        video = gr.Video(label="Input video", sources=["upload"])
        with gr.Row():
            fidelity = gr.Slider(0, 1, value=0.7, step=0.05, label="CodeFormer fidelity (higher preserves more identity)")
            batch_seconds = gr.Slider(1, 120, value=20, step=1, label="Batch duration (seconds)")
        submit = gr.Button("Submit restoration job", variant="primary")
        job_id = gr.Textbox(label="Job ID", interactive=False)
        submission = submit.click(
            create_job,
            inputs=[video, fidelity, batch_seconds],
            outputs=job_id,
            api_name="submit_job",
            queue=False,
        )
        with gr.Row():
            status_button = gr.Button("Refresh status")
            cancel_button = gr.Button("Cancel job")
            resume_button = gr.Button("Resume interrupted job")
        status = gr.JSON(label="Processing status and progress")
        status_button.click(get_job_status, inputs=job_id, outputs=status, api_name="job_status")
        cancel_button.click(cancel_job, inputs=job_id, outputs=status, api_name="cancel_job")
        resume = resume_button.click(resume_job, inputs=job_id, outputs=status, api_name="resume_job")
        processing = submission.then(
            process_job, inputs=job_id, outputs=status, api_name="process_job",
        )
        processing.failure(record_job_error, inputs=job_id, outputs=status)
        resumed_processing = resume.then(
            process_job, inputs=job_id, outputs=status, api_name="process_resumed_job",
        )
        resumed_processing.failure(record_job_error, inputs=job_id, outputs=status)
        result_button = gr.Button("Retrieve validated result")
        result = gr.File(label="Enhanced MP4")
        result_button.click(get_job_result, inputs=job_id, outputs=result, api_name="job_result")

    with gr.Tab("Inspect video"):
        inspection_video = gr.Video(label="Video to inspect", sources=["upload"])
        inspect_button = gr.Button("Analyze metadata")
        inspection = gr.JSON(label="FFprobe metadata")
        inspect_button.click(
            analyze_video,
            inputs=inspection_video,
            outputs=inspection,
            api_name="analyze_video",
        )

demo.queue(max_size=16)

if __name__ == "__main__":
    demo.launch()
