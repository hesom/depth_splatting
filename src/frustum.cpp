#include "frustum.h"

namespace splatting{

Frustum::Frustum(glm::mat4 projectionMatrix, glm::mat4 viewMatrix){
    // compute frustum from projection and view matrix

    // reproject corners of NDC cube
    glm::vec4 frontLeftBottom = glm::inverse(projectionMatrix) * glm::vec4(-1.0f, -1.0f, -1.0f, 1.0f);
    glm::vec4 frontLeftTop = glm::inverse(projectionMatrix) * glm::vec4(-1.0f, 1.0f, -1.0f, 1.0f);
    glm::vec4 frontRightBottom = glm::inverse(projectionMatrix) * glm::vec4(1.0f, -1.0f, -1.0f, 1.0f);
    glm::vec4 frontRightTop = glm::inverse(projectionMatrix) * glm::vec4(1.0f, 1.0f, -1.0f, 1.0f);
    glm::vec4 backLeftBottom = glm::inverse(projectionMatrix) * glm::vec4(-1.0f, -1.0f, 1.0f, 1.0f);
    glm::vec4 backLeftTop = glm::inverse(projectionMatrix) * glm::vec4(-1.0f, 1.0f, 1.0f, 1.0f);
    glm::vec4 backRightBottom = glm::inverse(projectionMatrix) * glm::vec4(1.0f, -1.0f, 1.0f, 1.0f);
    glm::vec4 backRightTop = glm::inverse(projectionMatrix) * glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);

    // transform to world space
    m_frontLeftBottom = glm::vec3(glm::inverse(viewMatrix) * (frontLeftBottom / frontLeftBottom.w));
    m_frontLeftTop = glm::vec3(glm::inverse(viewMatrix)  * (frontLeftTop / frontLeftTop.w));
    m_frontRightBottom = glm::vec3(glm::inverse(viewMatrix)  * (frontRightBottom / frontRightBottom.w));
    m_frontRightTop = glm::vec3(glm::inverse(viewMatrix)  * (frontRightTop / frontRightTop.w));
    m_backLeftBottom = glm::vec3(glm::inverse(viewMatrix)  * (backLeftBottom / backLeftBottom.w));
    m_backLeftTop = glm::vec3(glm::inverse(viewMatrix)  * (backLeftTop / backLeftTop.w));
    m_backRightBottom = glm::vec3(glm::inverse(viewMatrix)  * (backRightBottom / backRightBottom.w));
    m_backRightTop = glm::vec3(glm::inverse(viewMatrix)  * (backRightTop / backRightTop.w));

    m_backLeftBottom = m_frontLeftBottom + m_size*glm::normalize(m_backLeftBottom - m_frontLeftBottom);
    m_backRightBottom = m_frontRightBottom + m_size*glm::normalize(m_backRightBottom - m_frontRightBottom);
    m_backRightTop = m_frontRightTop + m_size*glm::normalize(m_backRightTop - m_frontRightTop);
    m_backLeftTop = m_frontLeftTop + m_size*glm::normalize(m_backLeftTop - m_frontLeftTop);

    // create buffer with frustum lines
    GLfloat vertices[] = {
        m_frontLeftBottom.x, m_frontLeftBottom.y, m_frontLeftBottom.z,
        m_frontLeftTop.x, m_frontLeftTop.y, m_frontLeftTop.z,
        m_frontRightBottom.x, m_frontRightBottom.y, m_frontRightBottom.z,
        m_frontRightTop.x, m_frontRightTop.y, m_frontRightTop.z,
        m_backLeftBottom.x, m_backLeftBottom.y, m_backLeftBottom.z,
        m_backLeftTop.x, m_backLeftTop.y, m_backLeftTop.z,
        m_backRightBottom.x, m_backRightBottom.y, m_backRightBottom.z,
        m_backRightTop.x, m_backRightTop.y, m_backRightTop.z,
        m_frontLeftBottom.x, m_frontLeftBottom.y, m_frontLeftBottom.z,
        m_backLeftBottom.x, m_backLeftBottom.y, m_backLeftBottom.z,
        m_frontRightBottom.x, m_frontRightBottom.y, m_frontRightBottom.z,
        m_backRightBottom.x, m_backRightBottom.y, m_backRightBottom.z,
        m_frontLeftTop.x, m_frontLeftTop.y, m_frontLeftTop.z,
        m_backLeftTop.x, m_backLeftTop.y, m_backLeftTop.z,
        m_frontRightTop.x, m_frontRightTop.y, m_frontRightTop.z,
        m_backRightTop.x, m_backRightTop.y, m_backRightTop.z,
        m_frontLeftBottom.x, m_frontLeftBottom.y, m_frontLeftBottom.z,
        m_frontRightBottom.x, m_frontRightBottom.y, m_frontRightBottom.z,
        m_frontLeftTop.x, m_frontLeftTop.y, m_frontLeftTop.z,
        m_frontRightTop.x, m_frontRightTop.y, m_frontRightTop.z,
        m_backLeftBottom.x, m_backLeftBottom.y, m_backLeftBottom.z,
        m_backRightBottom.x, m_backRightBottom.y, m_backRightBottom.z,
        m_backLeftTop.x, m_backLeftTop.y, m_backLeftTop.z,
        m_backRightTop.x, m_backRightTop.y, m_backRightTop.z
    };

    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);
    glGenBuffers(1, &m_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, m_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(GLfloat), (GLvoid*)0);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    // create shader program
    m_program = glCreateProgram();
    GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);
    auto vertexSourceStr = std::string(FRUSTUM_VERT_STR);
    const char *vertexSource = vertexSourceStr.c_str();
    glShaderSource(vertexShader, 1, &vertexSource, NULL);
    glCompileShader(vertexShader);
    if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
        throw std::runtime_error("Vertex shader compilation failed");
    }
    GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    auto fragmentSourceStr = std::string(FRUSTUM_FRAG_STR);
    const char *fragmentSource = fragmentSourceStr.c_str();
    glShaderSource(fragmentShader, 1, &fragmentSource, NULL);
    glCompileShader(fragmentShader);
    if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
        throw std::runtime_error("Fragment shader compilation failed");
    }
    glAttachShader(m_program, vertexShader);
    glAttachShader(m_program, fragmentShader);
    glLinkProgram(m_program);
    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);
}

Frustum::~Frustum() {
    glDeleteBuffers(1, &m_vbo);
    glDeleteVertexArrays(1, &m_vao);
    glDeleteProgram(m_program);
}

void Frustum::render(const glm::mat4 &modelview, const glm::mat4 &projection){
    glUseProgram(m_program);

    glEnable( GL_LINE_SMOOTH );
    glEnable( GL_POLYGON_SMOOTH );
    glHint( GL_LINE_SMOOTH_HINT, GL_NICEST );
    glHint( GL_POLYGON_SMOOTH_HINT, GL_NICEST );

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    auto modelview_loc = glGetUniformLocation(m_program, "modelview");
    auto projection_loc = glGetUniformLocation(m_program, "projection");

    glUniformMatrix4fv(modelview_loc, 1, GL_FALSE, glm::value_ptr(modelview));
    glUniformMatrix4fv(projection_loc, 1, GL_FALSE, glm::value_ptr(projection));

    glBindVertexArray(m_vao);
    glDrawArrays(GL_LINES, 0, 24);
    glBindVertexArray(0);
    glUseProgram(0);

    glDisable(GL_LINE_SMOOTH);
    glDisable(GL_POLYGON_SMOOTH);
    glDisable(GL_BLEND);
}

}